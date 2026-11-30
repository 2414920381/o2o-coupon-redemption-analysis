"""生成 O2O 线下领券及成交模拟数据。运行后可从头重现项目输入。"""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20261129
START = pd.Timestamp("2016-01-01")
END = pd.Timestamp("2016-06-30")
RECEIPT_COUNT = 19_000
NON_COUPON_ORDER_COUNT = 9_500
PROMOTIONS = {
    1001: "0.95",
    1002: "0.9",
    1003: "0.85",
    1004: "0.8",
    1005: "0.7",
    1006: "20:5",
    1007: "30:5",
    1008: "50:10",
    1009: "100:30",
    1010: "200:30",
}


def discount_depth(rule):
    if ":" in rule:
        minimum_order, reduction = map(float, rule.split(":"))
        return reduction / minimum_order
    return 1 - float(rule)


def generate_events(rng):
    """一行表示一次模拟领券或一笔未用券成交。"""
    days = pd.date_range(START, END)
    weekend = days.dayofweek.to_numpy() >= 5
    campaigns = days.isin(pd.to_datetime(["2016-02-14", "2016-05-01", "2016-06-18"]))
    receipt_weights = 1 + 0.38 * weekend + 2.3 * campaigns
    order_weights = 1 + 0.32 * weekend

    users = np.arange(1, 4201)
    merchants = np.arange(1, 96)
    engagement = rng.normal(0, 0.85, len(users))
    merchant_popularity = rng.lognormal(0, 0.58, len(merchants))
    issue_preference = np.exp(0.38 * engagement)
    purchase_preference = np.exp(0.68 * engagement)
    receipt_dates = pd.Series(rng.choice(days, RECEIPT_COUNT, p=receipt_weights / receipt_weights.sum()))
    receipt_users = rng.choice(users, RECEIPT_COUNT, p=issue_preference / issue_preference.sum())
    receipt_merchants = rng.choice(merchants, RECEIPT_COUNT, p=merchant_popularity / merchant_popularity.sum())

    coupon_types = rng.choice(list(PROMOTIONS), RECEIPT_COUNT, p=[0.07, 0.14, 0.12, 0.11, 0.07, 0.10, 0.10, 0.14, 0.08, 0.07])
    rules = pd.Series(coupon_types).map(PROMOTIONS)
    depths = rules.map(discount_depth).to_numpy()
    threshold = rules.str.contains(":").to_numpy()
    distances = rng.choice(11, RECEIPT_COUNT, p=[0.17, 0.15, 0.13, 0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05, 0.04])
    propensity = -1.15 + 4.2 * depths - 0.18 * distances - 0.35 * threshold + 0.66 * engagement[receipt_users - 1]
    will_redeem = rng.random(RECEIPT_COUNT) < (1 / (1 + np.exp(-propensity)))
    time_to_redeem = np.minimum(rng.geometric(0.18, RECEIPT_COUNT) - 1, 35)
    planned_purchase_dates = receipt_dates + pd.to_timedelta(time_to_redeem, unit="D")
    observed_purchase_dates = planned_purchase_dates.where(will_redeem & planned_purchase_dates.le(END))

    receipts = pd.DataFrame({
        "User_id": receipt_users,
        "Merchant_id": receipt_merchants,
        "Coupon_id": coupon_types,
        "Discount_rate": rules,
        "Distance": pd.Series(distances, dtype="Int64").mask(rng.random(RECEIPT_COUNT) < 0.09),
        "Date_received": receipt_dates.dt.strftime("%Y%m%d"),
        "Date": observed_purchase_dates.dt.strftime("%Y%m%d"),
    })

    store_weights = np.sqrt(merchant_popularity)
    profile = rng.choice(11, NON_COUPON_ORDER_COUNT, p=[0.2, 0.17, 0.15, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04, 0.035, 0.025])
    non_coupon_orders = pd.DataFrame({
        "User_id": rng.choice(users, NON_COUPON_ORDER_COUNT, p=purchase_preference / purchase_preference.sum()),
        "Merchant_id": rng.choice(merchants, NON_COUPON_ORDER_COUNT, p=store_weights / store_weights.sum()),
        "Coupon_id": pd.Series(pd.NA, index=range(NON_COUPON_ORDER_COUNT), dtype="Int64"),
        "Discount_rate": pd.NA,
        "Distance": pd.Series(profile, dtype="Int64").mask(rng.random(NON_COUPON_ORDER_COUNT) < 0.11),
        "Date_received": pd.NA,
        "Date": pd.Series(rng.choice(days, NON_COUPON_ORDER_COUNT, p=order_weights / order_weights.sum())).dt.strftime("%Y%m%d"),
    })

    events = pd.concat([receipts, non_coupon_orders], ignore_index=True)
    events.insert(0, "Record_id", np.arange(1, len(events) + 1))
    duplicated = events.iloc[rng.choice(len(events), 80, replace=False)]
    raw = pd.concat([events, duplicated], ignore_index=True)
    return raw.iloc[rng.permutation(len(raw))].reset_index(drop=True)


def main():
    output = Path(__file__).resolve().parent / "data" / "o2o_offline_events.csv"
    output.parent.mkdir(exist_ok=True)
    data = generate_events(np.random.default_rng(SEED))
    data.to_csv(output, index=False, encoding="utf-8-sig", na_rep="null")
    print(f"已生成 {len(data):,} 行模拟记录，含 80 行重复记录供清洗练习。")
    print(output)


if __name__ == "__main__":
    main()
