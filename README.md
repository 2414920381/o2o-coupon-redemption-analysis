# O2O 优惠券线下使用情况数据分析

[查看已运行的 Notebook](分析.ipynb) · [模拟 CSV](data/ccf_offline_stage1_train.csv) · [数据生成脚本](生成数据.py) · [B 站课程 P38–P45](https://www.bilibili.com/video/BV17BAGzdEEP/?p=38)

本项目按视频的分析顺序，用 Python、Pandas、Matplotlib 和 Seaborn 研究线下消费构成、持券客流与距离和折扣的关系，以及不同领券日的优惠券使用情况。

**数据为模拟数据。** 生成脚本参照课程的字段、分类总数、商家汇总表和每日柱状图构造 1,754,884 条记录。课堂表格中的商家均值和图中柱高按画面近似读取。用户与交易明细由程序生成，结果仅用于复现分析方法。

## 消费构成

| 消费类型 | 记录数 | 占全部记录 |
| --- | ---: | ---: |
| 有券未消费 | 977,900 | 55.7% |
| 无券消费 | 701,602 | 40.0% |
| 用券消费 | 75,382 | 4.3% |

4.3% 表示用券消费占全部记录的比例。若只看已领券的 1,053,282 条记录，其中 75,382 张券在观察期内使用，占 7.16%。

## 商家与领券日分析

有持券消费的 4,076 家商户中，1,431 家的平均距离档位为 0。各商家平均折扣率的均值为 0.88474。满减券按刚好达到门槛时的支付比例折算，数值越低，优惠力度越大。

按商家对持券消费用户去重后，16 家商户的人数超过 500。持券消费人数与平均距离档位的 Pearson 相关系数为 **−0.31**，与平均折扣率的相关系数为 **−0.20**。其中一家商户没有距离数据，涉及距离的计算使用其余 15 家。样本按课件汇总值模拟，相关性不能用来推断业务因果关系。

每日发券量按领券日统计。每天的已使用量指当天领取、截至 2016 年 6 月 30 日已使用的券数。两者相除可比较不同日期发出的券。167 个领券日中，3 月 21 日的使用占比最高，为 23.78%，1 月 25 日最低，为 1.52%。

## 对照课程

| 分集 | Notebook 内容 |
| --- | --- |
| [P38](https://www.bilibili.com/video/BV17BAGzdEEP/?p=38) | 介绍线下场景和 CSV 的 7 个字段 |
| [P39](https://www.bilibili.com/video/BV17BAGzdEEP/?p=39) | 解析日期，换算直折与满减，核对缺失值 |
| [P40](https://www.bilibili.com/video/BV17BAGzdEEP/?p=40) | 划分领券和消费状态，绘制消费占比饼图 |
| [P41](https://www.bilibili.com/video/BV17BAGzdEEP/?p=41) | 计算商家平均距离，绘制平均折扣率直方图 |
| [P42](https://www.bilibili.com/video/BV17BAGzdEEP/?p=42) | 筛选持券消费人数超过 500 的商家，按商家编号两次内连接 |
| [P43](https://www.bilibili.com/video/BV17BAGzdEEP/?p=43) | 计算 Pearson 相关系数，绘制热力图 |
| [P44](https://www.bilibili.com/video/BV17BAGzdEEP/?p=44) | 按领券日汇总发券量和已使用量 |
| [P45](https://www.bilibili.com/video/BV17BAGzdEEP/?p=45) | 绘制对数纵轴双系列柱状图与每日用券占比图 |

## 本地复现

在仓库根目录使用 Python 3.12 运行以下命令。图表优先使用系统中的苹方、微软雅黑、黑体或 Noto Sans CJK SC。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

打开 `分析.ipynb`，选择重启内核并运行全部单元格。CSV 已随仓库附带，需要重新生成时执行 `python 生成数据.py`。脚本使用固定随机种子，写回 `data/ccf_offline_stage1_train.csv`。
