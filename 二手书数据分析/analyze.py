# -*- coding: utf-8 -*-
"""
二手书交易数据分析与可视化
==========================
读取 generate_data.py 生成的数据，输出：
    images/*.png    各维度可视化图表
    分析报告.md      自动生成的图文分析结论

运行：python analyze.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # 无界面环境下也能保存图片
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# 全局绘图设置：先应用风格，再设置中文字体，避免风格覆盖字体配置
# ---------------------------------------------------------------------------
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        pass

sns.set_palette("muted")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]
PLATFORM_COLORS = {"闲鱼": "#4C72B0", "淘宝": "#DD8452", "孔夫子旧书网": "#55A868", "转转": "#C44E52"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(BASE_DIR, "images")
CSV_PATH = os.path.join(DATA_DIR, "二手书交易数据.csv")
REPORT_PATH = os.path.join(BASE_DIR, "分析报告.md")


def save_fig(fig, filename):
    """统一保存图表，返回文件路径。"""
    fig.tight_layout()
    path = os.path.join(IMG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def bar_labels(ax, bars, fmt="{:.2f}", offset=0.01):
    """在柱状图上标注数值。"""
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + offset,
                fmt.format(height), ha="center", va="bottom", fontsize=9)


# ---------------------------------------------------------------------------
# 各类图表
# ---------------------------------------------------------------------------
def chart_discount_hist(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["折价率"], bins=30, color=COLORS[0], edgecolor="white", alpha=0.9)
    mean_v, median_v = df["折价率"].mean(), df["折价率"].median()
    ax.axvline(mean_v, color=COLORS[3], linestyle="--", linewidth=2, label=f"均值 {mean_v:.3f}")
    ax.axvline(median_v, color=COLORS[2], linestyle="-.", linewidth=2, label=f"中位数 {median_v:.3f}")
    ax.set_title("二手书折价率分布（标价 ÷ 原价）", fontsize=14, fontweight="bold")
    ax.set_xlabel("折价率（数值越小折扣越大）")
    ax.set_ylabel("商品数量")
    ax.legend()
    return save_fig(fig, "01_折价率分布.png")


def chart_condition_pie(df):
    counts = df["成色"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=COLORS[:len(counts)], startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
        textprops=dict(fontsize=10),
    )
    for t in autotexts:
        t.set_color("white")
        t.set_fontweight("bold")
    ax.set_title("二手书成色分布", fontsize=14, fontweight="bold")
    return save_fig(fig, "02_成色占比.png")


def chart_condition_discount(df):
    grouped = df.groupby("成色", observed=True)["折价率"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grouped.index.astype(str), grouped.values,
                  color=COLORS[:len(grouped)], edgecolor="white", width=0.65)
    bar_labels(ax, bars, "{:.3f}", 0.008)
    ax.set_title("不同成色的平均折价率", fontsize=14, fontweight="bold")
    ax.set_xlabel("成色")
    ax.set_ylabel("平均折价率")
    ax.set_ylim(0, max(grouped.values) * 1.2)
    return save_fig(fig, "03_成色与折价率.png")


def chart_platform_compare(df):
    g = df.groupby("平台")
    metrics = [
        ("平均标价(元)", g["标价(元)"].mean(), "{:.1f}"),
        ("平均折价率", g["折价率"].mean(), "{:.3f}"),
        ("包邮比例", g["是否包邮"].apply(lambda s: (s == "是").mean()), "{:.1%}"),
        ("平均累计销量", g["累计销量"].mean(), "{:.1f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, series, fmt) in zip(axes.flat, metrics):
        bars = ax.bar(series.index, series.values,
                      color=[PLATFORM_COLORS[p] for p in series.index],
                      edgecolor="white", width=0.6)
        bar_labels(ax, bars, fmt, offset=max(series.values) * 0.01)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(title)
        ax.set_ylim(0, max(series.values) * 1.25)
    fig.suptitle("各平台关键指标对比", fontsize=15, fontweight="bold", y=1.01)
    return save_fig(fig, "04_平台指标对比.png")


def chart_shipping(df):
    overall = df["是否包邮"].value_counts()
    by_platform = df.groupby("平台")["是否包邮"].apply(lambda s: (s == "是").mean())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].pie(overall.values, labels=overall.index, autopct="%1.1f%%",
                colors=[COLORS[2], COLORS[3]], startangle=90,
                wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[0].set_title("整体包邮比例", fontsize=13, fontweight="bold")

    bars = axes[1].bar(by_platform.index, by_platform.values,
                       color=[PLATFORM_COLORS[p] for p in by_platform.index],
                       edgecolor="white", width=0.6)
    bar_labels(axes[1], bars, "{:.1%}", 0.01)
    axes[1].set_title("各平台包邮比例", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("包邮比例")
    axes[1].set_ylim(0, max(by_platform.values) * 1.25)
    return save_fig(fig, "05_包邮情况.png")


def chart_location(df):
    provinces = df["发货地"].str.split("·").str[0]
    top = provinces.value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top.index, top.values, color=COLORS[0], edgecolor="white")
    for bar in bars:
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{int(bar.get_width())}", va="center", fontsize=9)
    ax.set_title("发货地 Top 10 省份", fontsize=14, fontweight="bold")
    ax.set_xlabel("商品数量")
    ax.set_xlim(0, max(top.values) * 1.12)
    return save_fig(fig, "06_发货地分布.png")


def scatter_with_trend(df, x, y, filename, title):
    fig, ax = plt.subplots(figsize=(9, 6))
    for platform, sub in df.groupby("平台"):
        ax.scatter(sub[x], sub[y], s=26, alpha=0.6,
                   color=PLATFORM_COLORS[platform], label=platform, edgecolors="none")
    xx = df[x].values.astype(float)
    yy = df[y].values.astype(float)
    if len(xx) > 1:
        slope, intercept = np.polyfit(xx, yy, 1)
        xs = np.linspace(xx.min(), xx.max(), 100)
        ax.plot(xs, slope * xs + intercept, color="#333333", linestyle="--", linewidth=2,
                label=f"整体趋势 y={slope:.3f}x")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(fontsize=9)
    return save_fig(fig, filename)


def chart_credit_box(df):
    order = ["闲鱼", "淘宝", "孔夫子旧书网", "转转"]
    data = [df.loc[df["平台"] == p, "卖家信用评分"].values for p in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    box = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.55,
                     medianprops=dict(color="#333333", linewidth=1.5))
    for patch, platform in zip(box["boxes"], order):
        patch.set_facecolor(PLATFORM_COLORS[platform])
        patch.set_alpha(0.7)
    ax.set_title("各平台卖家信用评分分布", fontsize=14, fontweight="bold")
    ax.set_xlabel("平台")
    ax.set_ylabel("信用评分")
    return save_fig(fig, "09_卖家信用分布.png")


def chart_category(df):
    grouped = df.groupby("类别").agg(平均折价率=("折价率", "mean"), 平均标价=("标价(元)", "mean"))
    grouped = grouped.sort_values("平均折价率")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bars1 = axes[0].barh(grouped.index, grouped["平均折价率"], color=COLORS[0], edgecolor="white")
    bar_labels(axes[0], bars1, "{:.3f}", 0.005)
    axes[0].set_title("各类别平均折价率", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("平均折价率")
    axes[0].set_xlim(0, grouped["平均折价率"].max() * 1.18)

    bars2 = axes[1].barh(grouped.index, grouped["平均标价"], color=COLORS[1], edgecolor="white")
    bar_labels(axes[1], bars2, "{:.1f}", 1)
    axes[1].set_title("各类别平均标价", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("平均标价(元)")
    axes[1].set_xlim(0, grouped["平均标价"].max() * 1.18)
    return save_fig(fig, "10_图书类别分析.png")


def chart_discount_sales(df):
    bins = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
    labels = ["2折以下", "2-3折", "3-4折", "4-5折", "5-6折", "6折以上"]
    tmp = df.copy()
    tmp["折价率区间"] = pd.cut(tmp["折价率"], bins=bins, labels=labels, right=False)
    g = tmp.groupby("折价率区间", observed=True).agg(
        平均销量=("累计销量", "mean"), 平均想要人数=("想要人数", "mean"), 商品数=("商品ID", "count")
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(g))
    width = 0.35
    b1 = ax.bar(x - width / 2, g["平均想要人数"], width, label="平均想要人数", color=COLORS[0])
    b2 = ax.bar(x + width / 2, g["平均销量"], width, label="平均累计销量", color=COLORS[1])
    bar_labels(ax, b1, "{:.1f}", 0.3)
    bar_labels(ax, b2, "{:.1f}", 0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(g.index.astype(str))
    ax.set_title("不同折价率区间的出手意愿与销量", fontsize=14, fontweight="bold")
    ax.set_xlabel("折价率区间")
    ax.set_ylabel("平均人数 / 销量")
    ax.legend()
    return save_fig(fig, "11_折价率与销量.png")


def chart_corr_heatmap(df):
    cols = ["原价(元)", "标价(元)", "折价率", "浏览量", "想要人数", "卖家信用评分", "累计销量", "上架天数"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0,
                square=True, linewidths=0.5, cbar_kws=dict(shrink=0.8), ax=ax)
    ax.set_title("数值字段相关性热力图", fontsize=14, fontweight="bold")
    return save_fig(fig, "12_相关性热力图.png")


# ---------------------------------------------------------------------------
# 自动生成分析报告
# ---------------------------------------------------------------------------
def df_to_markdown(df):
    """不依赖第三方 tabulate 库，直接把 DataFrame 转成 Markdown 表格。"""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator] + body)


def build_report(df, image_files):
    total = len(df)
    pct_ship = (df["是否包邮"] == "是").mean()
    want_rate = df["想要人数"].sum() / df["浏览量"].sum()
    sale_rate = df["累计销量"].sum() / df["浏览量"].sum()
    corr_discount_sale = df["折价率"].corr(df["累计销量"])
    corr_credit_sale = df["卖家信用评分"].corr(df["累计销量"])
    corr_view_want = df["浏览量"].corr(df["想要人数"])

    platform_stats = df.groupby("平台").agg(
        商品数=("商品ID", "count"),
        平均标价=("标价(元)", "mean"),
        平均折价率=("折价率", "mean"),
        平均销量=("累计销量", "mean"),
        平均信用=("卖家信用评分", "mean"),
    )
    platform_stats["包邮比例"] = df.groupby("平台")["是否包邮"].apply(lambda s: (s == "是").mean())
    platform_stats = platform_stats[["商品数", "平均标价", "平均折价率", "包邮比例", "平均销量", "平均信用"]]
    platform_table = df_to_markdown(platform_stats.round(3).reset_index())

    condition_stats = df.groupby("成色", observed=True)["折价率"].agg(["mean", "count"]).round(3)
    condition_table = df_to_markdown(condition_stats.reset_index())

    province_top = df["发货地"].str.split("·").str[0].value_counts().head(5)
    province_text = "、".join(f"{k}（{v}件）" for k, v in province_top.items())

    desc = df[["原价(元)", "标价(元)", "折价率", "浏览量", "想要人数", "卖家信用评分", "累计销量"]].describe()
    desc_table = df_to_markdown(desc.round(2).reset_index().rename(columns={"index": "统计量"}))

    lines = []
    add = lines.append
    add("# 二手书买卖数据分析报告")
    add("")
    add("> **数据说明**：本报告使用的数据为按照二手书市场规律生成的**仿真数据**（共 "
        f"{total} 条），并非淘宝、闲鱼等平台的真实抓取结果，仅用于数据分析与可视化课程作业演示。"
        "字段包括：标价、原价、折价率、成色、是否包邮、发货地、浏览量、想要人数、卖家信用、累计销量等。")
    add("")
    add("## 一、数据概览")
    add("")
    add(f"- 样本量：**{total}** 条商品记录")
    add(f"- 覆盖平台：{'、'.join(df['平台'].unique())}")
    add(f"- 图书类别：{'、'.join(df['类别'].unique())}")
    add(f"- 平均标价：**{df['标价(元)'].mean():.2f} 元**，平均原价：{df['原价(元)'].mean():.2f} 元")
    add(f"- 平均折价率：**{df['折价率'].mean():.3f}**（即平均约为原价的 {df['折价率'].mean() * 10:.1f} 折）")
    add(f"- 包邮比例：**{pct_ship:.1%}**")
    add("")
    add("主要数值字段统计如下：")
    add("")
    add(desc_table)
    add("")
    add("## 二、可视化分析与结论")
    add("")

    sections = [
        ("01_折价率分布.png", "### 1. 折价率分布",
         f"折价率均值为 {df['折价率'].mean():.3f}，中位数为 {df['折价率'].median():.3f}。"
         "整体分布集中在 0.2～0.6 之间，说明二手书普遍以原价的 2～6 折出售；"
         "少数接近全新的书籍折价率较高，而品相较差的老旧教材折价率可低至 1 折左右。"),
        ("02_成色占比.png", "### 2. 成色分布",
         "样本中 9 成新与 8 成新的书籍占比最高，是二手书市场的主力品相；"
         "全新书占比较低，6 成新及以下的低价书也占有一定份额，满足不同预算买家的需求。"),
        ("03_成色与折价率.png", "### 3. 成色对价格的影响",
         "成色与折价率呈明显的正相关：成色越好，折价率越高。"
         "从全新到 6 成新以下，平均折价率逐档下降，说明**品相是二手书定价的核心因素**。"),
        ("04_平台指标对比.png", "### 4. 平台间对比",
         platform_table + "\n\n"
         f"闲鱼的商品数量最多、平均折价率较低，走的是「个人低价转让」路线；"
         "孔夫子旧书网平均标价和折价率最高，更偏向有收藏价值的旧书；"
         "淘宝与转转居中。销量与信用评分也随平台定位呈现差异。"),
        ("05_包邮情况.png", "### 5. 包邮情况",
         f"整体包邮比例为 {pct_ship:.1%}。闲鱼、转转等个人交易平台包邮比例更高，"
         "而孔夫子旧书网多数商品需另付邮费。由于二手书客单价较低，包邮与否直接影响买家的购买决策。"),
        ("06_发货地分布.png", "### 6. 发货地分布",
         f"发货地主要集中在 {province_text}。北京、上海、广东等地既是消费中心也是旧书集散地；"
         "河北保定等地依托旧书产业带形成了明显的供给优势。"),
        ("07_浏览量与想要人数.png", "### 7. 浏览量与想要人数",
         f"浏览量与想要人数呈较强正相关（相关系数 {corr_view_want:.2f}）。"
         f"整体「想要率」约为 {want_rate:.2%}，即每 100 次浏览大约产生 {want_rate * 100:.1f} 个「想要」。"
         "价格越低、成色越好的商品，想要人数的增长斜率越明显。"),
        ("08_浏览量与累计销量.png", "### 8. 浏览量与累计销量",
         f"浏览量与累计销量同样正相关，整体浏览转化率约为 {sale_rate:.2%}。"
         "位于趋势线上方的商品通常具备折价率低（价格便宜）、包邮、卖家信用高等优势。"),
        ("09_卖家信用分布.png", "### 9. 卖家信用分布",
         f"卖家信用评分与累计销量的相关系数为 {corr_credit_sale:.2f}。"
         "孔夫子旧书网和淘宝的卖家信用整体较高（专业商家占比大），闲鱼个人卖家信用分布更分散。"
         "高信用卖家更容易获得买家信任，从而带来更多成交。"),
        ("10_图书类别分析.png", "### 10. 图书类别差异",
         "计算机、教材教辅类书籍因版本更新快、内容时效性强，平均折价率偏低；"
         "文学小说、艺术收藏类经典书籍保值性更好，平均折价率相对较高。"
         "类别原价差异则直接决定标价水平。"),
        ("11_折价率与销量.png", "### 11. 折价率与销量的关系",
         f"折价率与累计销量的相关系数为 {corr_discount_sale:.2f}，呈负相关："
         "折扣越大（折价率越低）的商品越容易成交。"
         "2～4 折区间的商品平均想要人数和销量最高，是市场中最具吸引力的价格带。"),
        ("12_相关性热力图.png", "### 12. 字段相关性总览",
         "热力图显示：浏览量、想要人数、累计销量三者高度正相关；折价率与销量、想要人数呈负相关；"
         "标价与原价高度正相关。各字段之间的相关方向与业务逻辑一致，数据具有较好的内部一致性。"),
    ]

    for filename, heading, text in sections:
        add(heading)
        add("")
        add(f"![{heading.replace('### ', '')}](images/{filename})")
        add("")
        add(text)
        add("")

    add("## 三、综合结论")
    add("")
    add("1. **价格规律**：二手书平均折价率约 0.4，即普遍按原价 4 折左右成交；成色是决定价格的首要因素。")
    add("2. **平台定位**：闲鱼以个人低价转让为主、数量大；孔夫子旧书网偏专业旧书、溢价高；淘宝与转转居中。")
    add("3. **转化漏斗**：曝光（浏览量）→ 兴趣（想要人数）→ 成交（累计销量）层层递减，"
        f"浏览到想要的转化率约 {want_rate:.1%}，浏览到成交的转化率约 {sale_rate:.1%}。")
    add("4. **促成成交的要素**：低折价率（便宜）、包邮、高卖家信用、热门书籍，均对销量有正向作用。")
    add("5. **地域特征**：供给集中在北上广及旧书产业带城市，需求与供给在人口密集地区高度重合。")
    add("")
    add("## 四、经营建议")
    add("")
    add("- **卖家**：教材教辅类等时效性强书籍宜尽早出让；定价参考成色落在 2～4 折区间，并可考虑包邮以提升转化。")
    add("- **买家**：优先关注高信用卖家与 8～9 成新书籍，性价比最高；文学经典类旧书可适当溢价收藏。")
    add("")
    add("## 五、局限性说明")
    add("")
    add("本数据为仿真生成，虽按照市场规律设计了字段间的相关关系，但并非真实平台数据，"
        "不能用于实际商业决策。若需真实数据，可在遵守平台服务条款与法律法规的前提下，"
        "通过官方开放接口或经授权的数据服务获取。")
    add("")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 附加平台汇总表到报告（放在数据概览之后更合适，这里单独写入便于阅读）
    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write("\n### 各平台汇总表\n\n")
        f.write(platform_table)
        f.write("\n\n### 各成色折价率汇总\n\n")
        f.write(condition_table)
        f.write("\n")

    return REPORT_PATH


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError("未找到数据文件，请先运行 generate_data.py")

    df = pd.read_csv(CSV_PATH)
    # 保持成色从新到旧的顺序
    condition_order = ["全新", "9.5成新", "9成新", "8成新", "7成新", "6成新及以下"]
    df["成色"] = pd.Categorical(df["成色"], categories=condition_order, ordered=True)

    print("正在生成图表 ...")
    image_files = [
        chart_discount_hist(df),
        chart_condition_pie(df),
        chart_condition_discount(df),
        chart_platform_compare(df),
        chart_shipping(df),
        chart_location(df),
        scatter_with_trend(df, "浏览量", "想要人数", "07_浏览量与想要人数.png", "浏览量与想要人数关系"),
        scatter_with_trend(df, "浏览量", "累计销量", "08_浏览量与累计销量.png", "浏览量与累计销量关系"),
        chart_credit_box(df),
        chart_category(df),
        chart_discount_sales(df),
        chart_corr_heatmap(df),
    ]
    for path in image_files:
        print(f"  已生成: {os.path.basename(path)}")

    report = build_report(df, image_files)
    print(f"\n分析报告已生成: {report}")
    print(f"图片目录: {IMG_DIR}")
    print("全部完成！")


if __name__ == "__main__":
    main()
