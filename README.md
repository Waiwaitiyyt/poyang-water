# poyang-water

用 Sentinel-1 雷达影像重建鄱阳湖 2014-10 至 2026-12 的水面，共 481 次过境，网格 40 m。

**2022 年是这段记录里最干的一年，最近四年低水的日子偏长。单个日期的面积误差可以超过 20 %，三条验收标准只过了一条。**

## 结果

水文年从 7 月 1 日算起。A、C 是两个独立运行的分类器，只写两者都支持的结论。

| 水文年 | 低于 1500 km² 天数，A / C | 低于 1000 km² 天数，A / C | 最小面积 km²，A / C | 影像 |
|---|---|---|---|---|
| 2015 | 20 / 12 | 0 / 0 | 1321 / 1335 | 完整 |
| 2016 | 110 / 89 | 11 / 25 | 908 / 946 | 完整 |
| 2017 | 100 / 93 | 0 / 0 | 1077 / 1092 | 完整 |
| 2018 | 97 / 79 | 0 / 0 | 1192 / 1210 | 完整 |
| 2019 | 188 / 159 | 26 / 28 | 885 / 922 | 完整 |
| 2020 | 100 / 91 | 0 / 0 | 1038 / 1033 | 完整 |
| 2021 | 112 / 105 | 27 / 22 | 949 / 880 | 完整 |
| 2022 | 239 / 234 | 164 / 160 | 702 / 706 | 完整 |
| 2023 | 218 / 151 | 19 / 9 | 988 / 947 | 空档 60 天 |
| 2024 | 237 / 211 | 121 / 104 | 825 / 806 | 空档 60 天 |
| 2025 | 194 / 176 | 93 / 77 | 845 / 898 | 完整 |

- 低于 1500 km² 的天数每年约增加 16 天，p = 0.03（A）与 0.01（C）。完整年份只有 9 个，同时检验了 9 个指标，记录又从偏湿的 2015 年开始，**不足以说是长期趋势**。
- 2021–2026 与 2015–2020 相比，淹没时间减少 20 个百分点以上的面积为 450 / 366 km²，增加同样多的为 91 / 94 km²。只用 Sentinel-1A 重算，变化图的相关系数为 0.97 / 0.98。
- 本项目不做归因。

## 两个分类器

- **C** 参考前后各一次过境，是按事先规则选出并验收的那个。它在湖面骤降时反应迟钝，2024 年 9 月与官方水位明显矛盾。
- **A** 只看当天影像与像素历史，是看过结果之后加的，时间判断以它为主。

| 20 个验收日期，对 Sentinel-2 | A | C |
|---|---|---|
| 像素一致率中位数 | 91.7 % | 92.6 % |
| 面积相对差绝对值，中位数 / 最大 | 6.7 % / 26.9 % | 4.5 % / 22.2 % |

验收标准与判定见 [VALIDATION.md](VALIDATION.md)，设计、每次修订的时间与理由见 [DESIGN.md](DESIGN.md)。

## 与水文部门公布的数字对照

| 日期 | 公布值 | A，km² | C，km² | 来源 |
|---|---|---|---|---|
| 2022-08-06 | 星子站跌破 12 m | 1484 | 1670 | [澎湃新闻](https://m.thepaper.cn/newsDetail_forward_24249706) |
| 2023-07-20 | 跌破 12 m | 1464 | 1867 | 同上 |
| 2025-08-08 | 跌破 12 m | 1431 | 1702 | [中新社](https://news.ifeng.com/c/8p4tq517pMV) |
| 2016-11-03 | 10.6 m，通江水体 924 km² | 1494 | 1564 | [新华社](https://china.zjol.com.cn/gnxw/201611/t20161103_2044211.shtml) |
| 2023-08-15 | 12.15 m，通江水体 1510 km² | 1404 | 1519 | [澎湃新闻](https://m.thepaper.cn/newsDetail_forward_24249706) |

面积由前后两次过境线性内插。同一水位下 A 三年相差不到 4 %。另有两次跌破 12 m（2016-09-19、2024-09-10）因附近影像间隔超过 30 天，内插没有意义，数值在 `results/external.json`。通江水体不含与主湖断开的小湖，口径不同，不能直接比大小。

## 已知限制

- 露出的光滑湖床有时被当成水，湖最干时面积可能偏大。常见的 Otsu 自动阈值在这里更严重：2022-10-14 高估到约 3.5 倍。
- 参考水面 VV 高于 −17 dB 的 22 次大风过境不采用，规则是看过结果后定的。
- 28.63°N 以南的军山湖、青岚湖在堤后，不计入；湖区内仍有少数堤后小湖。
- 光学参照对湿泥滩和水草区本身有歧义。

## 复现

影像匿名读取自 Microsoft Planetary Computer，约需 30 GB 磁盘。按顺序运行：

```
uv sync
uv run python src/inventory.py        # 影像目录
uv run python src/jrc.py && uv run python src/mask.py
uv run python src/fetch.py 0 1        # 可分多路：fetch.py <序号> <路数>
uv run python src/s2list.py && uv run python src/s2.py
uv run python src/train.py && uv run python src/validate.py
uv run python src/train_a.py
uv run python src/series.py 0 1 && uv run python src/series.py merge
MODEL=_a uv run python src/series.py 0 1 && MODEL=_a uv run python src/series.py merge
uv run python src/analyse.py && MODEL=_a uv run python src/analyse.py
uv run python src/external.py && uv run python src/web_data.py
```

`web/` 是交互网页，用任意静态服务器打开。

## 数据来源与署名

- 含经修改的 Copernicus Sentinel 数据（Contains modified Copernicus Sentinel data 2014–2026）。Sentinel-1、Sentinel-2，[使用条款](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice)。
- Sentinel-1 用的是 Microsoft Planetary Computer 的 [Sentinel-1 RTC](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc) 产品，由 Catalyst 处理，CC BY 4.0。本项目把它重采样到 40 m，再分成水和非水。
- 湖区范围和 `data/jrc.npz` 裁自 JRC Global Surface Water，Source: EC JRC/Google。Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature* 540, 418–422. [doi:10.1038/nature20584](https://doi.org/10.1038/nature20584)

本项目由 Claude Code 编写和运行，没有经过同行评审。

## 许可证

代码和本项目产出的结果用 [MIT](LICENSE)。上面列出的原始数据仍按各自的条款使用，转用时请保留署名。
