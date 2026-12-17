"""
Kermiche (2014), "Too Much of a Good Thing? A Review of Volatility
Extensions in Black-Scholes" -- the paper's claims tested on REAL market data.

The paper is a literature review and has no data set of its own. This script
downloads real data and checks the paper's main claims on it:

  Data A  Option chain of SPY (S&P 500 ETF), today's snapshot, Yahoo Finance
  Data B  Daily history of the S&P 500 index and the CBOE volatility indices
          VIX9D, VIX, VIX3M, VIX6M, VIX1Y (implied vol for 9 days ... 1 year)

  Section 1    Real smile / surface vs a single Black-Scholes volatility
  Section 2    Calibrate Black-Scholes, Merton (jumps), Heston (stochastic vol)
               and Bates (stochastic vol + jumps) to the real surface and
               compare errors for short and long maturities
  Section 2.3  Dupire local volatility: reprice real options by Monte Carlo
  Section 3    Real dynamics of implied volatility: correlation with the
               index, behaviour in crises, PCA of the VIX term structure
  Section 4    Synthesis table filled with the numbers obtained

Run:   pip install numpy scipy pandas matplotlib yfinance
       python volatility_real_data.py            # downloads fresh data
       python volatility_real_data.py --offline  # reuses the CSV files in data/

The downloaded data are saved to data/ so the results can be reproduced.
Output: figures_real/*.png and results_real.txt.

Known limits of free data (say so at the defense):
  * Yahoo gives only today's option snapshot, not a history of surfaces;
    the dynamics in section 3 therefore use the VIX family of indices.
  * SPY options are American; for out-of-the-money options the early
    exercise premium is small, so European formulas are used.
  * Quotes can be stale or wide; filters below remove the worst of them.
"""

import os
import sys
from datetime import datetime, timezone
from math import factorial

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq, least_squares
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures_real")
os.makedirs(DATA, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

TICKER = "SPY"
DIV_YIELD = 0.012            # SPY dividend yield, approx.
TARGET_DAYS = [10, 21, 45, 75, 120, 180, 270, 365]
INDEX_TICKERS = {"^GSPC": "SPX", "^VIX9D": "VIX9D", "^VIX": "VIX", "^VIX3M": "VIX3M",
                 "^VIX6M": "VIX6M", "^VIX1Y": "VIX1Y", "^IRX": "TBILL3M"}
VIX_TENOR_DAYS = {"VIX9D": 9, "VIX": 30, "VIX3M": 93, "VIX6M": 182, "VIX1Y": 365}

LOG = []


def say(text=""):
    print(text)
    LOG.append(text)


plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
AMBER, TEAL, GREY, RED, BLUE = "#E39B2F", "#2E7D7A", "#7A8794", "#C2503D", "#4A6FA5"


# ===========================================================================
# Data
# ===========================================================================
def download_data():
    import yfinance as yf
    say(f"Downloading data from Yahoo Finance ({datetime.now():%Y-%m-%d %H:%M}) ...")
    hist = yf.download(list(INDEX_TICKERS), start="2007-01-01", auto_adjust=False, progress=False)["Close"]
    hist = hist.rename(columns=INDEX_TICKERS)
    hist.to_csv(os.path.join(DATA, "indices_daily.csv"))

    tk = yf.Ticker(TICKER)
    spot = float(tk.history(period="5d")["Close"].dropna().iloc[-1])
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    expiries = pd.to_datetime(list(tk.options))
    days = np.array([(e - today).days for e in expiries])
    chosen = []
    for target in TARGET_DAYS:
        i = int(np.argmin(np.abs(days - target)))
        if days[i] >= 5 and expiries[i] not in chosen:
            chosen.append(expiries[i])
    frames = []
    for e in chosen:
        ch = tk.option_chain(e.strftime("%Y-%m-%d"))
        for kind, df in (("call", ch.calls), ("put", ch.puts)):
            df = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]].copy()
            df["type"], df["expiry"] = kind, e.strftime("%Y-%m-%d")
            frames.append(df)
    chain = pd.concat(frames, ignore_index=True)
    chain["spot"], chain["date"] = spot, today.strftime("%Y-%m-%d")
    chain.to_csv(os.path.join(DATA, f"{TICKER.lower()}_options.csv"), index=False)
    say(f"Saved {len(chain)} option quotes for {len(chosen)} expiries and "
        f"{len(hist)} days of index history to {DATA}")


def load_data():
    chain = pd.read_csv(os.path.join(DATA, f"{TICKER.lower()}_options.csv"))
    hist = pd.read_csv(os.path.join(DATA, "indices_daily.csv"), index_col=0, parse_dates=True)
    return chain, hist


# ===========================================================================
# Black-Scholes with dividend yield, implied volatility
# ===========================================================================
def bs_price(S, K, T, r, q, sigma, kind="call"):
    K = np.asarray(K, float)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "call":
        return call
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)        # put-call parity


def bs_vega(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, T, r, q, kind="call"):
    f = lambda s: bs_price(S, K, T, r, q, s, kind) - price
    try:
        if f(1e-3) > 0 or f(4.0) < 0:
            return np.nan
        return brentq(f, 1e-3, 4.0)
    except ValueError:
        return np.nan


def prepare_surface(chain, r, q):
    """Clean the option chain and compute market implied volatilities."""
    df = chain.copy()
    S = float(df["spot"].iloc[0])
    date = pd.Timestamp(df["date"].iloc[0])
    df["T"] = (pd.to_datetime(df["expiry"]) - date).dt.days / 365.0
    # Price of an option: the live two-sided quote when one exists, otherwise the last
    # traded price. Outside US market hours Yahoo often returns zero bid/ask for the
    # whole chain but a valid lastPrice, so without this fallback the surface is empty.
    quote_ok = (df["bid"] > 0) & (df["ask"] > df["bid"])
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["price"] = np.where(quote_ok, df["mid"], df["lastPrice"])
    F = S * np.exp((r - q) * df["T"])
    df["moneyness"] = df["strike"] / F
    df = df[quote_ok | (df["lastPrice"] > 0)]
    df = df[df["openInterest"].fillna(0) > 0]
    # Relative-spread filter applies only where a real two-sided quote exists
    df = df[~quote_ok | ((df["ask"] - df["bid"]) / df["mid"] < 0.5)]
    # Out-of-the-money options only: puts below the forward, calls above
    df = df[((df["type"] == "put") & (df["moneyness"] < 1.0)) | ((df["type"] == "call") & (df["moneyness"] >= 1.0))]
    df = df[(df["moneyness"] > 0.75) & (df["moneyness"] < 1.25)]
    df["iv"] = [implied_vol(p, S, k, t, r, q, kind) for p, k, t, kind in
                zip(df["price"], df["strike"], df["T"], df["type"])]
    df = df[(df["iv"] > 0.03) & (df["iv"] < 1.5)].copy()
    # Equivalent call price (parity) so that all models can be compared on calls
    df["call_mid"] = np.where(df["type"] == "call", df["price"],
                              df["price"] + S * np.exp(-q * df["T"]) - df["strike"] * np.exp(-r * df["T"]))
    df["vega"] = np.maximum(bs_vega(S, df["strike"].values, df["T"].values, r, q, df["iv"].values), 1e-3)
    return df.sort_values(["T", "strike"]).reset_index(drop=True), S, date


# ===========================================================================
# Model prices: Merton, Heston, Bates (Fourier)
# ===========================================================================
# Integration grid for the Fourier inversion. A long range is needed for very short
# maturities, where the integrand decays slowly.
_U, _W = np.polynomial.legendre.leggauss(1200)
U = 0.5 * 1000 * (_U + 1) + 1e-8
WQ = 0.5 * 1000 * _W


def cf_bates(u, T, S, r, q, v0, kappa, theta, xi, rho, lam=0.0, mu_j=0.0, delta=0.0):
    iu = 1j * u
    d = np.sqrt((rho * xi * iu - kappa) ** 2 + xi ** 2 * (iu + u ** 2))
    g = (kappa - rho * xi * iu - d) / (kappa - rho * xi * iu + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi ** 2 * ((kappa - rho * xi * iu - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (kappa - rho * xi * iu - d) / xi ** 2 * (1 - e) / (1 - g * e)
    k = np.exp(mu_j + 0.5 * delta ** 2) - 1
    jumps = lam * T * (np.exp(iu * mu_j - 0.5 * delta ** 2 * u ** 2) - 1 - iu * k)
    return np.exp(iu * (np.log(S) + (r - q) * T) + C + D * v0 + jumps)


def fourier_calls(K, T, S, r, q, **p):
    K = np.atleast_1d(np.asarray(K, float))
    lnK = np.log(K)[:, None]
    f1 = cf_bates(U - 1j, T, S, r, q, **p) / cf_bates(np.array(-1j), T, S, r, q, **p)
    f2 = cf_bates(U, T, S, r, q, **p)
    kern = np.exp(-1j * U[None, :] * lnK) / (1j * U[None, :])
    P1 = 0.5 + (kern * f1).real @ WQ / np.pi
    P2 = 0.5 + (kern * f2).real @ WQ / np.pi
    return S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2


def merton_calls(K, T, S, r, q, sigma, lam, mu_j, delta, n_terms=40):
    K = np.asarray(K, float)
    F = S * np.exp((r - q) * T)
    k = np.exp(mu_j + 0.5 * delta ** 2) - 1
    price = 0.0
    for n in range(n_terms):
        Fn = F * np.exp(-lam * k * T) * (1 + k) ** n
        sn = np.sqrt(sigma ** 2 * T + n * delta ** 2)
        d1 = (np.log(Fn / K) + 0.5 * sn ** 2) / sn
        w = np.exp(-lam * T) * (lam * T) ** n / factorial(n)
        price = price + w * np.exp(-r * T) * (Fn * norm.cdf(d1) - K * norm.cdf(d1 - sn))
    return price


MODELS = {
    "Black-Scholes": dict(names=["sigma"], x0=[0.18], lo=[0.01], hi=[2.0]),
    "Merton (jumps)": dict(names=["sigma", "lam", "mu_j", "delta"],
                           x0=[0.12, 0.5, -0.10, 0.10], lo=[0.01, 0.0, -0.6, 0.01], hi=[1.0, 5.0, 0.3, 0.6]),
    "Heston (SV)": dict(names=["v0", "kappa", "theta", "xi", "rho"],
                        x0=[0.03, 2.0, 0.04, 0.6, -0.7], lo=[0.001, 0.05, 0.001, 0.05, -0.999],
                        hi=[1.0, 15.0, 1.0, 5.0, 0.999]),
    "Bates (SV + jumps)": dict(names=["v0", "kappa", "theta", "xi", "rho", "lam", "mu_j", "delta"],
                               x0=[0.03, 2.0, 0.04, 0.5, -0.6, 0.3, -0.10, 0.10],
                               lo=[0.001, 0.05, 0.001, 0.05, -0.999, 0.0, -0.6, 0.01],
                               hi=[1.0, 15.0, 1.0, 5.0, 0.999, 5.0, 0.3, 0.6]),
}


def model_calls(name, params, K, T, S, r, q):
    if name == "Black-Scholes":
        return bs_price(S, K, T, r, q, params["sigma"])
    if name == "Merton (jumps)":
        return merton_calls(K, T, S, r, q, **params)
    return fourier_calls(K, T, S, r, q, **params)


def calibrate(name, surf, S, r, q):
    spec = MODELS[name]
    groups = [(T, g) for T, g in surf.groupby("T")]

    def resid(x):
        p = dict(zip(spec["names"], x))
        out = []
        for T, g in groups:
            c = model_calls(name, p, g["strike"].values, T, S, r, q)
            out.append((c - g["call_mid"].values) / g["vega"].values)   # ~ error in implied vol
        return np.nan_to_num(np.concatenate(out) * 100, nan=50.0)
    res = least_squares(resid, spec["x0"], bounds=(spec["lo"], spec["hi"]), max_nfev=400)
    return dict(zip(spec["names"], res.x))


def model_ivs(name, params, surf, S, r, q):
    ivs = []
    for T, g in surf.groupby("T"):
        c = model_calls(name, params, g["strike"].values, T, S, r, q)
        ivs += [implied_vol(ci, S, k, T, r, q) for ci, k in zip(c, g["strike"].values)]
    return np.array(ivs)


# ===========================================================================
def section_1(surf, S, date):
    say("=" * 76)
    say(f"SECTION 1. Real implied volatility of {TICKER} options, {date:%Y-%m-%d} (spot {S:.2f})")
    say("=" * 76)
    say(f"Options kept after cleaning: {len(surf)} on {surf['T'].nunique()} expiries")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cmap = plt.get_cmap("viridis")
    Ts = sorted(surf["T"].unique())
    for i, T in enumerate(Ts):
        g = surf[surf["T"] == T]
        ax.plot(g["moneyness"], g["iv"] * 100, "o-", ms=2.5, lw=1.4, color=cmap(i / max(len(Ts) - 1, 1)),
                label=f"{T * 365:.0f} days")
        atm = g.iloc[(g["moneyness"] - 1).abs().argmin()]
        mny, ivs = g["moneyness"].values, g["iv"].values
        skew = ((np.interp(0.95, mny, ivs) - np.interp(1.05, mny, ivs)) * 100
                if mny.min() <= 0.95 and mny.max() >= 1.05 else np.nan)
        say(f"  {T * 365:4.0f} days: ATM IV {atm['iv']:.1%}, IV(95%) - IV(105%) = {skew:5.1f} vol points")
    ax.set_xlabel("Moneyness K / F"); ax.set_ylabel("Implied volatility, %")
    ax.set_title(f"{TICKER} implied volatility smile by maturity, {date:%Y-%m-%d}")
    ax.legend(fontsize=7, ncol=2); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "1_real_smile.png")); plt.close()
    say(f"  Spread of implied vols across all options: {surf['iv'].min():.1%} ... {surf['iv'].max():.1%}")
    say("=> With one constant sigma Black-Scholes cannot match all these prices (paper, section 1).\n")


def section_2(surf, S, r, q):
    say("=" * 76)
    say("SECTION 2. Calibrating the models of the paper to the real surface")
    say("=" * 76)
    short = surf["T"] <= 45 / 365
    results = {}
    for name in MODELS:
        params = calibrate(name, surf, S, r, q)
        ivm = model_ivs(name, params, surf, S, r, q)
        err = (ivm - surf["iv"].values) * 100
        results[name] = dict(params=params, iv=ivm,
                             all=np.sqrt(np.nanmean(err ** 2)),
                             short=np.sqrt(np.nanmean(err[short.values] ** 2)) if short.any() else np.nan,
                             long=np.sqrt(np.nanmean(err[~short.values] ** 2)) if (~short).any() else np.nan)
        ptxt = ", ".join(f"{k}={v:.3g}" for k, v in params.items())
        say(f"{name:<20} RMSE all {results[name]['all']:5.2f} | <=45 days {results[name]['short']:5.2f} | "
            f">45 days {results[name]['long']:5.2f} vol pts")
        say(f"{'':<20} {ptxt}")

    best_short = min(results, key=lambda n: results[n]["short"])
    best_long = min(results, key=lambda n: results[n]["long"])
    say(f"\nBest model for short maturities: {best_short}; for long maturities: {best_long}")
    h = results["Heston (SV)"]["params"]
    say(f"Heston correlation rho = {h['rho']:+.2f}, vol of vol = {h['xi']:.2f} "
        f"(the paper: SV needs a strongly negative rho to produce the skew)")
    say("Paper's expectations: jumps help short maturities, SV helps the term structure,")
    say("SV + jumps fits best. Compare with the numbers above.\n")

    # Figure: market vs models for the shortest and a longer maturity
    Ts = sorted(surf["T"].unique())
    pick = [Ts[0], Ts[min(len(Ts) - 1, len(Ts) // 2)]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    colors = {"Black-Scholes": GREY, "Merton (jumps)": AMBER, "Heston (SV)": TEAL, "Bates (SV + jumps)": RED}
    for ax, T in zip(axes, pick):
        mask = (surf["T"] == T).values
        ax.plot(surf.loc[mask, "moneyness"], surf.loc[mask, "iv"] * 100, "o", color="k", ms=3, label="Market")
        for name, res in results.items():
            ax.plot(surf.loc[mask, "moneyness"], res["iv"][mask] * 100, lw=2, color=colors[name], label=name)
        ax.set_title(f"{T * 365:.0f} days to expiry"); ax.set_xlabel("Moneyness K / F")
        ax.set_ylabel("Implied volatility, %")
    axes[0].legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2_model_fits.png")); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(results)
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [results[n]["short"] for n in names], 0.4, color=RED, label="<= 45 days")
    ax.bar(xs + 0.2, [results[n]["long"] for n in names], 0.4, color=TEAL, label="> 45 days")
    ax.set_xticks(xs); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylabel("RMSE, implied vol points"); ax.set_title("Pricing error on real options")
    ax.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, "2_model_errors.png")); plt.close()
    return results


def section_2_3(surf, S, r, q, bates_params):
    say("=" * 76)
    say("SECTION 2.3. Dupire local volatility built from the (smoothed) real surface")
    say("=" * 76)
    say("Raw quotes are too noisy to differentiate twice, so the calibrated Bates surface is")
    say("used as a smooth interpolation of the real prices before applying Dupire's formula.")
    Tmax = max(min(surf["T"].max(), 1.0), 0.3)
    Ts = np.geomspace(0.004, Tmax, 45)                    # dense near t = 0, where local vol changes fast
    ks = np.linspace(-0.45, 0.35, 81)                     # log(K / forward)
    # Total implied variance w(k, T) of the smoothed surface
    w = np.empty((len(Ts), len(ks)))
    for i, T in enumerate(Ts):
        F = S * np.exp((r - q) * T)
        K = F * np.exp(ks)
        c = fourier_calls(K, T, S, r, q, **bates_params)
        otm = np.where(ks < 0, c - S * np.exp(-q * T) + K * np.exp(-r * T), c)   # OTM puts / calls
        kinds = np.where(ks < 0, "put", "call")
        iv = np.array([implied_vol(p, S, k, T, r, q, kd) if p > 1e-8 * S else np.nan
                       for p, k, kd in zip(otm, K, kinds)])               # tiny prices = numerical noise
        iv = pd.Series(iv).interpolate(limit_direction="both").values
        w[i] = iv ** 2 * T
    # Dupire's formula written in implied variance (Gatheral, 2006) -- numerically stable
    dwdT = np.gradient(w, Ts, axis=0)
    dwdk = np.gradient(w, ks, axis=1)
    d2wdk2 = np.gradient(dwdk, ks, axis=1)
    K_ = ks[None, :]
    denom = (1 - K_ / w * dwdk + 0.25 * (-0.25 - 1 / w + K_ ** 2 / w ** 2) * dwdk ** 2 + 0.5 * d2wdk2)
    lv = np.sqrt(np.clip(dwdT / np.maximum(denom, 1e-4), 1e-4, 4.0))
    lv = np.clip(lv, 0.03, 1.5)

    kin = (ks > -0.3) & (ks < 0.25)
    tin = Ts >= 0.05                                       # very short times are shown off the scale
    Z = lv[np.ix_(tin, kin)] * 100
    plt.figure(figsize=(7, 4.4))
    cs = plt.contourf(np.exp(ks[kin]), Ts[tin], np.minimum(Z, np.percentile(Z, 99)), levels=20, cmap="viridis")
    plt.colorbar(cs, label="Local volatility, %")
    plt.xlabel("Price level / forward price"); plt.ylabel("Time, years")
    plt.title(f"Dupire local volatility implied by {TICKER} options")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "2_3_local_vol.png")); plt.close()

    # Monte Carlo repricing of the real quotes for one expiry
    Tlist = sorted(surf["T"].unique())
    T_test = min(Tlist, key=lambda t: abs(t - 0.25))
    g = surf[surf["T"] == T_test]
    interp = RegularGridInterpolator((Ts, ks), lv, bounds_error=False, fill_value=None)
    rng = np.random.default_rng(1)
    n_paths = 100_000
    # Small steps at the start, where local volatility changes fastest
    grid = np.concatenate([[0.0], np.geomspace(1e-4, T_test, 300)])
    X = np.zeros(n_paths)                                  # X = log(S_t / F_t)
    for t0, t1 in zip(grid[:-1], grid[1:]):
        dt = t1 - t0
        t = min(max(t0, Ts[0]), Ts[-1])
        sig = interp(np.column_stack([np.full(n_paths, t), np.clip(X, ks[0], ks[-1])]))
        X += -0.5 * sig ** 2 * dt + sig * np.sqrt(dt) * rng.standard_normal(n_paths)
    St = S * np.exp((r - q) * T_test) * np.exp(X)
    K = g["strike"].values
    mc = np.exp(-r * T_test) * np.maximum(St[:, None] - K[None, :], 0).mean(axis=0)
    iv_mc = np.array([implied_vol(c, S, k, T_test, r, q) for c, k in zip(mc, K)])
    err = (iv_mc - g["iv"].values) * 100
    say(f"Monte Carlo with local vol vs real quotes, {T_test * 365:.0f} days, {len(K)} options:")
    say(f"  RMSE {np.sqrt(np.nanmean(err ** 2)):.2f} vol pts, max |error| {np.nanmax(np.abs(err)):.2f} vol pts")
    sel = np.linspace(0, len(K) - 1, min(7, len(K))).astype(int)
    say(f"  {'Strike':>8}{'Market IV':>11}{'Local vol':>11}")
    for i in sel:
        say(f"  {K[i]:8.1f}{g['iv'].values[i]:11.2%}{iv_mc[i]:11.2%}")
    say("=> Local vol reproduces today's prices (its strength in the paper). Its weakness, the")
    say("   dynamics of the surface, cannot be seen in one snapshot; see section 3.\n")
    return np.sqrt(np.nanmean(err ** 2))


def section_3(hist):
    say("=" * 76)
    say("SECTION 3. Real dynamics of implied volatility (CBOE VIX indices)")
    say("=" * 76)
    vix = hist["VIX"].dropna()
    peak_2008 = vix["2008-09-01":"2008-12-31"]
    if len(peak_2008):
        say(f"VIX close peak in autumn 2008: {peak_2008.max():.1f} on {peak_2008.idxmax():%Y-%m-%d} "
            f"(paper cites 80.6 on 2008-10-27)")
    say(f"VIX close range {vix.index[0]:%Y}-{vix.index[-1]:%Y}: {vix.min():.1f} ... {vix.max():.1f}, "
        f"median {vix.median():.1f}")

    df = pd.DataFrame({"ret": np.log(hist["SPX"]).diff(), "dvix": hist["VIX"].diff()}).dropna()
    corr_all = df["ret"].corr(df["dvix"])
    roll = df["ret"].rolling(250).corr(df["dvix"])
    periods = {"2008 crisis (Sep 2008 - Mar 2009)": ("2008-09-01", "2009-03-31"),
               "COVID crash (Feb - Apr 2020)": ("2020-02-15", "2020-04-30")}
    say(f"Correlation of S&P 500 daily returns with VIX changes, whole sample: {corr_all:+.2f}")
    for lab, (a, b) in periods.items():
        sub = df[a:b]
        if len(sub) > 20:
            say(f"  {lab}: {sub['ret'].corr(sub['dvix']):+.2f}")
    if corr_all < 0:
        say("=> Negative, as the paper's rho < 0 requires: the 'leverage effect' behind the skew.")
    else:
        say("=> Not negative: this would contradict the paper's explanation of the skew.")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(vix.index, vix, color=AMBER, lw=1)
    axes[0].set_ylabel("VIX"); axes[0].set_title("VIX, the market's implied volatility, and its link to the index")
    if len(peak_2008):
        axes[0].annotate(f"{peak_2008.max():.1f}", (peak_2008.idxmax(), peak_2008.max()), fontsize=8,
                         xytext=(10, -5), textcoords="offset points")
    axes[1].plot(roll.index, roll, color=TEAL, lw=1.2)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("1-year rolling corr\n(return, change in VIX)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "3_1_vix_history.png")); plt.close()

    # PCA of the VIX term structure (implied vol for 9 days ... 1 year)
    cols = [c for c in VIX_TENOR_DAYS if c in hist.columns]
    ts = hist[cols].dropna()
    X = ts.diff().dropna()
    X = X - X.mean()
    _, sv, Vt = np.linalg.svd(X.values, full_matrices=False)
    explained = sv ** 2 / np.sum(sv ** 2)
    say(f"\nPCA of daily changes of the VIX term structure ({', '.join(cols)}), "
        f"{ts.index[0]:%Y-%m-%d} to {ts.index[-1]:%Y-%m-%d}, {len(X)} days:")
    labels = ["level", "slope", "curvature"]
    for i in range(min(3, len(cols))):
        say(f"  PC{i + 1} ({labels[i]}): {explained[i]:.1%}")
    say(f"  First 2: {explained[:2].sum():.1%}; first 3: {explained[:3].sum():.1%} "
        f"(paper: 2-3 factors explain 60-95% of the surface)")
    say("  Note: this is the maturity dimension only; the strike dimension needs a history of")
    say("  full option surfaces, which free sources do not provide.")

    days = [VIX_TENOR_DAYS[c] for c in cols]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(range(1, len(cols) + 1), explained * 100, color=[AMBER] * 3 + [GREY] * (len(cols) - 3))
    axes[0].set_xlabel("Component"); axes[0].set_ylabel("Variance explained, %")
    axes[0].set_title("PCA of the real VIX term structure")
    for i, c in enumerate([AMBER, TEAL, RED][:min(3, len(cols))]):
        load = Vt[i] * np.sign(Vt[i].sum() if i == 0 else Vt[i][0] - Vt[i][-1])
        axes[1].plot(days, load, "o-", color=c, lw=2, label=f"PC{i + 1}: {labels[i]}")
    axes[1].axhline(0, color="k", lw=0.8); axes[1].set_xscale("log")
    axes[1].set_xticks(days); axes[1].set_xticklabels([f"{d}d" for d in days])
    axes[1].set_xlabel("Maturity of the VIX index"); axes[1].set_title("Factor loadings")
    axes[1].legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, "3_2_pca_vix_term_structure.png")); plt.close()
    return corr_all, explained


def section_4(fit, lv_err, corr_all, explained):
    say("=" * 76)
    say("SECTION 4. Synthesis table of the paper, with the numbers from real data")
    say("=" * 76)
    w = [20, 30, 30]
    say(f"{'Model':<{w[0]}}{'RMSE <=45 days, vol pts':<{w[1]}}{'RMSE >45 days, vol pts':<{w[2]}}")
    say("-" * sum(w))
    for name, res in fit.items():
        say(f"{name:<{w[0]}}{res['short']:<{w[1]}.2f}{res['long']:<{w[2]}.2f}")
    say(f"{'Local volatility':<{w[0]}}{'reprices quotes with RMSE ' + format(lv_err, '.2f'):<{w[1] + w[2]}}")
    say(f"{'Market models':<{w[0]}}corr(return, dVIX) = {corr_all:+.2f}; "
        f"2 PCA factors = {explained[:2].sum():.0%} of VIX term-structure moves")


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    if not offline:
        download_data()
    chain, hist = load_data()
    r = float(hist["TBILL3M"].dropna().iloc[-1]) / 100 if "TBILL3M" in hist else 0.04
    q = DIV_YIELD
    say(f"Risk-free rate (3-month T-bill): {r:.2%}; dividend yield: {q:.2%}\n")
    surf, S, date = prepare_surface(chain, r, q)
    section_1(surf, S, date)
    fit = section_2(surf, S, r, q)
    lv_err = section_2_3(surf, S, r, q, fit["Bates (SV + jumps)"]["params"])
    corr_all, explained = section_3(hist)
    section_4(fit, lv_err, corr_all, explained)
    surf.to_csv(os.path.join(DATA, "cleaned_surface.csv"), index=False)
    with open(os.path.join(HERE, "results_real.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    print(f"\nFigures: {OUT}\nReport: {os.path.join(HERE, 'results_real.txt')}")
