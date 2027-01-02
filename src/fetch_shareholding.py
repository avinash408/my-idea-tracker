#!/usr/bin/env python3
from io import StringIO
import time
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup
import random

BASE_DIR = Path(__file__).resolve().parents[1]
MASTER = BASE_DIR / "data" / "master" / "stock_master_final.csv"
OUT_SHP = BASE_DIR / "data" / "processed" / "shareholding.parquet"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def scrape_screener_shareholding(session: requests.Session, url: str, isin: str, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=10)
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"  HTTP 429 for {isin} — cooling down {wait}s (attempt {attempt + 1}/{max_retries})", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"  HTTP {resp.status_code} for {isin}", flush=True)
                return None

            soup = BeautifulSoup(resp.content, "html.parser")
            section = soup.find("section", id="shareholding")
            if not section:
                return None

            table = section.find("table")
            if not table:
                return None

            df = pd.read_html(StringIO(str(table)))[0]
            df = df.rename(columns={df.columns[0]: "category"})
            df["category"] = (
                df["category"]
                .astype(str)
                .str.replace(r"\s*\+\s*$", "", regex=True)
                .str.strip()
            )

            melted = df.melt(id_vars=["category"], var_name="quarter", value_name="pct")
            melted["pct"] = pd.to_numeric(
                melted["pct"].astype(str).str.replace("%", "", regex=False).str.strip(),
                errors="coerce",
            )
            melted["isin"] = isin
            return melted
        except Exception as e:
            print(f"  Failed {isin}: {e}", flush=True)
            return None
    return None

def save_parquet(existing_df: pd.DataFrame, records: list):
    if not records:
        return existing_df

    full_shp = pd.concat(records, ignore_index=True)
    pivoted = full_shp.pivot_table(
        index=["isin", "quarter"], columns="category", values="pct", aggfunc="first"
    ).reset_index()

    pivoted["quarter_dt"] = pd.to_datetime(pivoted["quarter"], format="%b %Y", errors="coerce")
    pivoted = pivoted.dropna(subset=["quarter_dt"])

    if not existing_df.empty:
        combined = pd.concat([existing_df, pivoted], ignore_index=True)
        combined = combined.drop_duplicates(subset=["isin", "quarter"], keep="last")
    else:
        combined = pivoted

    combined = combined.sort_values(["isin", "quarter_dt"]).reset_index(drop=True)

    for stakeholder in ["Promoters", "FIIs", "DIIs"]:
        if stakeholder in combined.columns:
            combined[f"{stakeholder}_delta"] = combined.groupby("isin")[stakeholder].diff()

    OUT_SHP.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(OUT_SHP, index=False, compression="snappy")
    print(
        f"  [SAVED] {len(combined)} rows for {combined['isin'].nunique()} stocks -> {OUT_SHP}",
        flush=True,
    )
    return combined


def main():
    master = pd.read_csv(MASTER)
    if "screener_url" not in master.columns:
        print("ERROR: 'screener_url' column not found in stock_master_final.csv")
        return

    valid_rows = master[
        master["screener_url"].notna() & (master["screener_url"].astype(str).str.strip() != "")
    ].reset_index(drop=True)

    existing_df = pd.DataFrame()
    existing_isins = set()
    if OUT_SHP.exists():
        loaded = pd.read_parquet(OUT_SHP)
        # Only resume if the file contains real, varied data (ignores old dummy 18.5 rows)
        if "FIIs" in loaded.columns and loaded["FIIs"].nunique() > 1:
            existing_df = loaded
            existing_isins = set(existing_df["isin"].astype(str).unique())
            print(f"Resuming: skipping {len(existing_isins)} already-scraped stocks", flush=True)
        else:
            print("Existing shareholding.parquet has uniform/dummy values; starting fresh.", flush=True)

    valid_rows = valid_rows[~valid_rows["isin"].astype(str).isin(existing_isins)].reset_index(drop=True)
    total = len(valid_rows)
    print(f"Found {total} stocks remaining to scrape", flush=True)

    if total == 0:
        print("Nothing left to scrape!")
        return

    records = []
    ok_count = 0
    session = requests.Session()
    session.headers.update(HEADERS)

    try:
        for idx, row in valid_rows.iterrows():
            url = str(row["screener_url"]).strip()
            isin = str(row["isin"]).strip()
            res = scrape_screener_shareholding(session, url, isin)
            if res is not None and not res.empty:
                records.append(res)
                ok_count += 1

            if (idx + 1) % 10 == 0 or (idx + 1) == total:
                print(
                    f"Progress: {idx + 1}/{total} processed | {ok_count} succeeded",
                    flush=True,
                )

            if records and (idx + 1) % 50 == 0:
                existing_df = save_parquet(existing_df, records)
                records = []

            time.sleep(random.uniform(1.2, 2.0))
    except KeyboardInterrupt:
        print("\nInterrupted by user — saving progress before exiting...", flush=True)
    finally:
        if records:
            save_parquet(existing_df, records)


if __name__ == "__main__":
    main()
