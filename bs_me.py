import numpy as np
import pandas as pd
import datetime as dt
import math
import time
import os
from scipy.stats import norm
from kiteconnect import KiteConnect
import gspread
from oauth2client.service_account import ServiceAccountCredentials


# Zerodha API credentials
api_key = ‘xxxxxxxx’
api_secret = 'xxxxxxxxxxxxxxxx'
access_token = 'xxxxxxxxxxxxxx'


kite = KiteConnect(api_key=api_key)
kite.set_access_token(access_token)


# Google Sheets setup
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
credentials_path = os.path.join(os.path.dirname(__file__), "credentials.json")
creds = ServiceAccountCredentials.from_json_keyfile_name(credentials_path, scope)
client = gspread.authorize(creds)
sheet = client.open("P&L").sheet1  # Sheet must match name exactly


def log_trade_gsheet(trade_row):
    try:
        sheet.append_row(trade_row)
        print("Trade logged to Google Sheet.")
    except Exception as e:
        print("Google Sheet log failed:", e)


# --- Intraday parameters ---
intraday_days = 45          # Lookback days for intraday data
lookback_bars = 50          # Lookback window for S/R bars (15min)
prob_threshold = 0.55
overvalued_threshold = 1.05
undervalued_threshold = 0.95
risk_free_rate = 0.07
risk_points = 20            # 20 points SL for options trade
vol_threshold = 0.20        # 20% annual vol threshold
SLEEP_SECONDS = 60          # loop sleep time


def fetch_nifty_intraday_kite(days=intraday_days):
    instrument_token = 256265  # NIFTY 50 index
    end = dt.datetime.now()
    start = end - dt.timedelta(days=days)
    data = kite.historical_data(instrument_token, start, end, interval="15minute")
    df = pd.DataFrame(data)
    return df


def get_nifty_spot():
    spot = kite.ltp('NSE:NIFTY 50')['NSE:NIFTY 50']['last_price']
    print(f"Current NIFTY spot: {spot}")
    return spot


def fetch_all_option_instruments():
    instruments = pd.DataFrame(kite.instruments("NFO"))
    return instruments[instruments['name'] == 'NIFTY']


def get_strikewindow(instruments, spot):
    strikes = instruments['strike'].unique()
    sorted_strikes = sorted(strikes)
    atm_idx = min(range(len(sorted_strikes)), key=lambda i: abs(sorted_strikes[i] - spot))
    window = sorted_strikes[max(atm_idx - 2, 0):min(atm_idx + 3, len(sorted_strikes))]
    return window


def bs_price(option_type, S, K, T, r, sigma, q=0.0):
    if T <= 0 or sigma <= 0:
        return max(0.0, (S - K) if option_type == 'call' else (K - S))
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == 'call':
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    else:
        return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def estimate_gbm_params(prices):
    logrets = np.log(prices / prices.shift(1)).dropna()
    bars_per_day = 26.0  # approx 6.5h / 15min
    mu_bar = logrets.mean()
    sigma_bar = logrets.std(ddof=1)

    mu_daily = mu_bar * bars_per_day
    sigma_daily = sigma_bar * math.sqrt(bars_per_day)

    mu_annual = mu_daily * 252.0
    sigma_annual = sigma_daily * math.sqrt(252.0)
    return float(mu_annual), float(sigma_annual)


def simulate_gbm_prob(S0, mu_annual, sigma_annual, n_sim=15000, seed=42):
    np.random.seed(seed)
    bars_per_year = 252.0 * 26.0
    dt_bar = 1.0 / bars_per_year  # one 15â€‘min step
    Z = np.random.normal(size=n_sim)
    ST = S0 * np.exp((mu_annual - 0.5 * sigma_annual**2) * dt_bar +
                     sigma_annual * math.sqrt(dt_bar) * Z)
    return np.mean(ST < S0)


def get_option_ltp(tradingsymbol):
    return kite.ltp(f"NFO:{tradingsymbol}")[f"NFO:{tradingsymbol}"]["last_price"]


def find_major_sr(df, window=lookback_bars):
    major_resistance = df['high'].rolling(window=window).max().iloc[-1]
    major_support = df['low'].rolling(window=window).min().iloc[-1]
    return major_resistance, major_support


def main():
    print("INTRADAY STRATEGY STARTED.")
    intraday_df = fetch_nifty_intraday_kite(days=intraday_days)
    all_opt_instruments = fetch_all_option_instruments()

    while True:
        try:
            spot = get_nifty_spot()
            strikes_window = get_strikewindow(all_opt_instruments, spot)
            today = dt.date.today()
            now = dt.datetime.now()
            expiry_dates = sorted(all_opt_instruments['expiry'].unique())
            expiry = expiry_dates[0]

            # Update intraday df with latest candles
            latest_intraday = fetch_nifty_intraday_kite(days=intraday_days)
            px_hist = latest_intraday['close']

            # Support/Resistance
            major_res, major_sup = find_major_sr(latest_intraday)
            print(f"Major Resistance: {major_res}, Major Support: {major_sup}")

            if len(px_hist) < lookback_bars:
                print("Not enough intraday bars for stats, skipping.")
                time.sleep(SLEEP_SECONDS)
                continue

            mu_annual, sigma_annual = estimate_gbm_params(px_hist)
            prob_fall = simulate_gbm_prob(spot, mu_annual, sigma_annual)

            # sigma_annual is annual vol; 0.20 = 20% annual vol
            reward_points = risk_points * 2 if sigma_annual < vol_threshold else risk_points

            for strike in strikes_window:
                ce_row = all_opt_instruments[
                    (all_opt_instruments['strike'] == strike) &
                    (all_opt_instruments['instrument_type'] == 'CE') &
                    (all_opt_instruments['expiry'] == expiry)
                ]
                pe_row = all_opt_instruments[
                    (all_opt_instruments['strike'] == strike) &
                    (all_opt_instruments['instrument_type'] == 'PE') &
                    (all_opt_instruments['expiry'] == expiry)
                ]
                if ce_row.empty or pe_row.empty:
                    print(f"No matching contracts for strike {strike}.")
                    continue

                call_symbol = ce_row['tradingsymbol'].values[0]
                put_symbol = pe_row['tradingsymbol'].values[0]
                lot_size = int(ce_row['lot_size'].values[0])

                try:
                    call_mkt = get_option_ltp(call_symbol)
                    put_mkt = get_option_ltp(put_symbol)
                except Exception as e:
                    print("LTP fetch error:", e)
                    continue

                # 1â€‘day BS for reference
                T = 1 / 252.0
                call_bs = bs_price('call', spot, strike, T, risk_free_rate, sigma_annual)
                put_bs = bs_price('put', spot, strike, T, risk_free_rate, sigma_annual)

                call_over = call_mkt > call_bs * overvalued_threshold
                call_under = call_mkt < call_bs * undervalued_threshold
                put_over = put_mkt > put_bs * overvalued_threshold
                put_under = put_mkt < put_bs * undervalued_threshold

                # Entry gate: price between support and resistance
                entry_allowed = (spot > major_sup and spot < major_res)

                # REMOVED mispricing condition - now only checks probability + S/R
                if prob_fall > prob_threshold and entry_allowed:
                    entry_price = call_mkt
                    action = "SELL"
                    target = entry_price - reward_points
                    stop_loss = entry_price + risk_points

                    # Demo exit: random target/SL hit
                    exit_price = target if np.random.rand() > 0.5 else stop_loss
                    pnl = (entry_price - exit_price) * lot_size
                    comment = "Profit" if pnl > 0 else "Loss"

                    log_trade_gsheet([
                        str(today), now.strftime('%H:%M:%S'), call_symbol, action,
                        entry_price, exit_price, lot_size, pnl, "", comment
                    ])
                    print(f"{comment}: {action} {call_symbol} at {entry_price} exit {exit_price} PnL: {pnl}")

                # You can extend similar blocks for BUY PUT, SHORT PUT, BUY CALL using prob_fall and market conditions

        except Exception as e:
            print(f"Main loop error: {e}")

        print(f"Sleeping for {SLEEP_SECONDS} seconds...\n")
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    main()
