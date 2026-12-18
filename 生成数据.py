"""生成与 P38–P45 课堂样本同规模、同字段的 O2O 模拟 CSV。"""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20261129
START = pd.Timestamp("2016-01-01")
LAST_RECEIPT = pd.Timestamp("2016-06-15")
END = pd.Timestamp("2016-06-30")
COUPON_RECEIPTS = 1_053_282
COUPON_PURCHASES = 75_382
NO_COUPON_PURCHASES = 701_602
N_CUSTOMERS = 200_000
N_MERCHANTS = 4_076
ZERO_DISTANCE_SHOPS = 1_431
# P42 表格中的商家编号、去重人数、距离均值和折扣率均值（按画面近似读取）。
# 它们是合成样本的目标。分析时只读取 CSV，重新计算每项指标。
POPULAR = np.array([
    (5341, 2800, 0.168598, 0.826036),
    ( 760, 2627, 0.349866, 0.799873),
    (3381, 2248, 1.652429, 0.744150),
    (6485, 2029, 0.368567, 0.770439),
    (2099, 1401, 0.960872, 0.900000),
    (2934, 1310, 1.114833, 0.830000),
    ( 450, 1094, 0.892164, 0.819274),
    (3532,  968, 0.272498, 0.852289),
    (7555,  925, 1.329977, 0.828381),
    (1520,  870,   np.nan, 0.925632),
    (6901,  855, 0.557895, 0.834165),
    (3621,  851, 0.472799, 0.747565),
    (4142,  832, 0.555882, 0.900000),
    (1379,  587,  0.70625, 0.830096),
    (1469,  584,   2.0928, 0.721870),
    (1433,  559, 1.054962, 0.825959),
])
POPULAR_SHOP_CUSTOMERS = POPULAR[:, 1].astype(int)
# 每种优惠规则的折后支付比例递增，便于在相邻规则间抽样。
COUPON_RULES = np.array(["0.2", "0.5", "0.6", "100:30", "20:5", "50:10", "30:5",
                         "200:30", "0.9", "0.95", "0.97", "0.99"])
RATES = np.array([.20, .50, .60, .70, .75, .80, .83, .85, .90, .95, .97, .99])

# 参照 P45 两张图估读的相对柱高，单位不代表张数。每个数对应一个领券日。
# 发券图是对数轴，每约 43 个高度单位表示 10 倍，使用率图是线性轴。
LOG_ISSUE_PROFILE = np.array([
    50, 50, 49, 50, 54, 56, 55, 60, 60, 58, 54, 56, 68, 68,
    70, 69, 69, 64, 64, 64, 64, 64, 120, 130, 140, 122, 116, 127,
    143, 127, 128, 112, 106, 114, 110, 90, 82, 127, 74, 64, 84, 82,
    86, 86, 86, 52, 54, 52, 50, 53, 58, 53, 53, 50, 52, 56,
    58, 62, 64, 58, 58, 50, 50, 56, 58, 60, 52, 54, 54, 60,
    56, 60, 60, 52, 56, 54, 54, 58, 60, 60, 104, 104, 104, 103,
    106, 110, 110, 76, 80, 80, 80, 84, 84, 83, 84, 86, 83, 91,
    86, 84, 86, 85, 88, 87, 90, 92, 92, 88, 90, 88, 90, 91,
    98, 90, 96, 90, 90, 94, 95, 94, 90, 82, 82, 72, 75, 84,
    78, 80, 86, 86, 80, 88, 86, 90, 93, 94, 91, 100, 102, 104,
    111, 116, 110, 106, 106, 108, 100, 96, 110, 92, 91, 96, 98, 102,
    98, 93, 92, 94, 92, 93, 96, 93, 91, 87, 100, 86, 84,
])
USE_RATE_PROFILE = np.array([
    80, 75, 77, 102, 93, 111, 97, 86, 75, 75, 89, 81, 84, 83,
    85, 59, 67, 59, 61, 79, 71, 68, 20, 13, 9, 17, 23, 19,
    20, 21, 22, 25, 23, 21, 23, 67, 81, 23, 23, 43, 15, 21,
    18, 17, 22, 69, 65, 81, 77, 79, 61, 69, 79, 65, 65, 77,
    65, 55, 52, 71, 47, 55, 75, 87, 76, 63, 77, 79, 76, 55,
    87, 65, 59, 69, 55, 71, 67, 65, 71, 65, 141, 137, 129, 114,
    93, 79, 76, 42, 41, 38, 38, 27, 23, 21, 21, 20, 19, 19,
    27, 26, 23, 22, 23, 25, 37, 25, 25, 23, 31, 27, 27, 47,
    27, 39, 31, 37, 39, 35, 46, 41, 40, 49, 49, 99, 87, 83,
    85, 74, 58, 58, 87, 69, 107, 85, 69, 51, 79, 55, 49, 49,
    95, 68, 93, 103, 103, 81, 48, 48, 23, 57, 57, 45, 57, 51,
    52, 55, 49, 54, 55, 55, 45, 41, 40, 41, 50, 45, 62,
])


def allocate(total, weights):
    """按权重分配整数张数，余数优先分给小数部分较大的日期。"""
    expected = total * weights / weights.sum()
    counts = expected.astype(int)
    extra = total - counts.sum()
    counts[np.argsort(counts - expected)[:extra]] += 1
    return counts


def sample_receipt_dates(rng):
    dates = pd.date_range(START, LAST_RECEIPT)
    issued = allocate(COUPON_RECEIPTS, 10 ** (LOG_ISSUE_PROFILE / 43))
    used = allocate(COUPON_PURCHASES, issued * USE_RATE_PROFILE)
    assert len(issued) == len(dates) and (issued > used).all()
    return rng.permutation(np.repeat(dates, used)), np.repeat(dates, issued - used)


def discount_rules(rng, rows):
    indexes = rng.choice([3, 4, 5, 6, 7, 8, 9, 10], rows,
                         p=[.02, .03, .04, .06, .15, .30, .30, .10])
    return pd.array(indexes + 1001, dtype="Int16"), COUPON_RULES[indexes]


def around_mean(rng, count, levels, target):
    """用相邻两档模拟一组观测，使均值接近目标值。"""
    high = np.searchsorted(levels, target, side="right").clip(1, len(levels) - 1)
    a, b = levels[high - 1], levels[high]
    n_high = round(count * (target - a) / (b - a))
    return rng.permutation(np.repeat([a, b], [count - n_high, n_high]))


def date_values(dates):
    return pd.DatetimeIndex(dates).strftime("%Y%m%d")


def redeemed_records(rng, merchants, receipt_dates):
    n_popular = len(POPULAR_SHOP_CUSTOMERS)
    other_shops = N_MERCHANTS - n_popular
    weights = rng.lognormal(0, 0.6, other_shops)
    remaining_orders = COUPON_PURCHASES - POPULAR_SHOP_CUSTOMERS.sum()
    other_counts = 1 + rng.multinomial(remaining_orders - other_shops, weights / weights.sum())
    counts = np.concatenate([POPULAR_SHOP_CUSTOMERS, other_counts])
    assert counts[n_popular:].max() <= 500
    shop_ids = np.repeat(merchants, counts)
    customers = np.concatenate([
        *[rng.choice(N_CUSTOMERS, size=count, replace=False) + 1 for count in POPULAR_SHOP_CUSTOMERS],
        rng.integers(1, N_CUSTOMERS + 1, size=remaining_orders),
    ])

    # 普通商家保留近距离、远距离及全部距离未知的情形。
    distances = rng.choice(11, COUPON_PURCHASES, p=[.35, .14, .11, .09, .07, .06, .05, .04, .035, .03, .025])
    first_event = np.cumsum(counts) - counts
    distances[first_event] = np.maximum(distances[first_event], 1)
    distances[np.isin(shop_ids, merchants[n_popular:n_popular + ZERO_DISTANCE_SHOPS])] = 0
    distances[np.isin(shop_ids, merchants[-25:])] = 10
    missing = rng.random(COUPON_PURCHASES) < .08
    missing[first_event] = False
    missing[np.isin(shop_ids, merchants[-90:-25])] = True

    # 让商家平均折扣率的分布接近 P41 直方图。
    centers = np.array([.2, .5, .6, .720, .803, .883, .9576])
    targets = np.repeat(centers, [5, 20, 25, 373, 630, 1160, 1847])
    targets = np.clip(rng.permutation(targets) + rng.uniform(-.031, .031, other_shops), .2, .99)
    targets = np.r_[POPULAR[:, 3], targets]
    rates = np.empty(COUPON_PURCHASES)
    for i, (start, count) in enumerate(zip(first_event, counts)):
        block = slice(start, start + count)
        rates[block] = around_mean(rng, count, RATES, targets[i])
        if i < n_popular:
            target = POPULAR[i, 2]
            missing[block] = np.isnan(target)
            if np.isfinite(target):
                distances[block] = around_mean(rng, count, np.arange(11), target)
    indexes = np.searchsorted(RATES, rates)
    coupon_ids = pd.array(indexes + 1001, dtype="Int16")
    rules = COUPON_RULES[indexes]
    distance_values = pd.array(distances, dtype="Int8")
    distance_values[missing] = pd.NA

    gap = np.minimum(rng.geometric(0.23, COUPON_PURCHASES) - 1, 30)
    purchase_dates = pd.DatetimeIndex(receipt_dates) + pd.to_timedelta(gap, unit="D")
    purchase_dates = purchase_dates.where(purchase_dates <= END, END)
    return pd.DataFrame({
        "User_id": customers,
        "Merchant_id": shop_ids,
        "Coupon_id": coupon_ids,
        "Discount_rate": rules,
        "Distance": distance_values,
        "Date_received": date_values(receipt_dates),
        "Date": date_values(purchase_dates),
    })


def other_records(rng, merchants, receipt_dates=None):
    received = receipt_dates is not None
    rows = len(receipt_dates) if received else NO_COUPON_PURCHASES
    distance_values = pd.array(rng.integers(0, 11, size=rows), dtype="Int8")
    if received:
        coupon_ids, rules = discount_rules(rng, rows)
        purchases = pd.NA
        receipts = date_values(receipt_dates)
    else:
        coupon_ids = pd.Series(pd.NA, dtype="Int16", index=range(rows))
        rules, receipts = pd.NA, pd.NA
        purchase_days = pd.date_range(START, END)
        weekend = purchase_days.dayofweek.to_numpy() >= 5
        weights = 1 + 0.24 * weekend
        purchases = date_values(rng.choice(purchase_days, size=rows, p=weights / weights.sum()))
    return pd.DataFrame({
        "User_id": rng.integers(1, N_CUSTOMERS + 1, size=rows),
        "Merchant_id": rng.choice(merchants, size=rows),
        "Coupon_id": coupon_ids,
        "Discount_rate": rules,
        "Distance": distance_values,
        "Date_received": receipts,
        "Date": purchases,
    })


def generate_events(rng):
    popular_ids = POPULAR[:, 0].astype(int)
    available = np.setdiff1d(np.arange(1, 8857), popular_ids)
    others = rng.choice(available, N_MERCHANTS - len(popular_ids), replace=False)
    merchants = np.r_[popular_ids, others]
    used_dates, unused_dates = sample_receipt_dates(rng)
    events = pd.concat([
        redeemed_records(rng, merchants, used_dates),
        other_records(rng, merchants, unused_dates),
        other_records(rng, merchants),
    ], ignore_index=True)
    # P39 中 Distance 共有 106,003 条缺失，已用券部分保留各店的原有距离分布。
    missing = 106_003 - events["Distance"].isna().sum()
    other_rows = rng.choice(len(events) - COUPON_PURCHASES, missing, replace=False)
    events.loc[other_rows + COUPON_PURCHASES, "Distance"] = pd.NA
    return events.iloc[rng.permutation(len(events))].reset_index(drop=True)


def main():
    target = Path(__file__).resolve().parent / "data" / "ccf_offline_stage1_train.csv"
    target.parent.mkdir(exist_ok=True)
    data = generate_events(np.random.default_rng(SEED))
    data.to_csv(target, index=False, encoding="utf-8", na_rep="null")
    print(f"已生成 {len(data):,} 行模拟记录。")
    print(target)


if __name__ == "__main__":
    main()
