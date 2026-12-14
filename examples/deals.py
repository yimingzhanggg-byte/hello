"""Curated bridge deals covering classic declarer play themes and theoretical edge cases.

Includes 7 benchmark test cases:
1. Simple Finesse (标准飞牌)
2. Safety Play (安全打法)
3. Suit Split / Drop vs Finesse (牌型概率)
4. Ruffing in the Short Trump Hand (短将吃)
5. Two-Way Finesse — Strategy Fusion Case (两面飞牌 Strategy Fusion 偏差案例)
6. Slam Make% vs Expected IMP Divergence (满贯成约率与期望IMP严格分歧案例)
7. Principle of Restricted Choice (限制性选择原理 飞牌 vs 砸牌)
"""

from __future__ import annotations

from engine.cards import (
    Contract,
    Denom,
    DoubledState,
    Hand,
    Seat,
    Vulnerability,
    parse_card_sequence,
)
from engine.game_state import FullDealRecord


def get_example_deals() -> dict[str, FullDealRecord]:
    """Return all built-in validated example deals keyed by display name."""
    deals: dict[str, FullDealRecord] = {}

    # 1. 标准飞牌 (Simple Finesse) — 6S by South, Both Vul
    deals["1. 标准飞牌 (6♠ 黑桃飞牌)"] = FullDealRecord(
        title="标准飞牌：6♠ 黑桃飞牌",
        description=(
            "南北叫到 6♠（双方有局），另一桌定约 4♠+2 (+680)。"
            "西家首攻 ♣Q。庄家拥有红心、方块、草花共 8 墩顶张，黑桃持 AQ654 对 873，"
            "必须依靠黑桃飞牌争取 12 墩。"
        ),
        contract=Contract(
            level=6,
            denom=Denom.SPADES,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.BOTH,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AQ654.AK2.A32.A2"),
            Seat.NORTH: Hand.from_pbn("873.Q54.KQ4.K543"),
            Seat.WEST: Hand.from_pbn("KT2.JT98.JT9.QJ9"),
            Seat.EAST: Hand.from_pbn("J9.763.8765.T876"),
        },
        play_sequence=tuple(parse_card_sequence("CQ C3 C6 CA")),
        benchmark_ns_score=680,
        other_table_contract=Contract(
            level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH
        ),
        notes="理论参考：单明手下从明手出小黑桃飞 Q 约 50% 成功（优于直接拔 A 砸单张 K）。",
    )

    # 2. 安全打法 (Safety Play) — 4S by South, NS Vul
    deals["2. 安全打法 (4♠ 九张将牌防 4-0)"] = FullDealRecord(
        title="安全打法：4♠ 九张将牌防 4-0 分布",
        description=(
            "南北 4♠（南北有局），另一桌 4♠= (+620)。西家首攻 ♥J。"
            "庄家有 1 墩方块输张和 1 墩草花输张，将牌持 AKJ95 对 T842（缺 Q763）。"
            "先拔大牌可安全防范单侧 4-0 分布。"
        ),
        contract=Contract(
            level=4,
            denom=Denom.SPADES,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.NS,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AKJ95.AK2.A32.32"),
            Seat.NORTH: Hand.from_pbn("T842.Q43.K54.A54"),
            Seat.WEST: Hand.from_pbn(".JT987.QJ98.KQJT"),
            Seat.EAST: Hand.from_pbn("Q763.65.T76.9876"),
        },
        play_sequence=tuple(parse_card_sequence("HJ H3 H5 HA")),
        benchmark_ns_score=620,
        other_table_contract=Contract(
            level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NS
        ),
        notes="经典安全打法：9张将牌缺 Q 时，允许输 1 墩将牌，先拔大牌可防范单侧 4-0 分布。",
    )

    # 3. 牌型概率 (Suit Split / Drop vs Finesse) — 7NT by South, NV
    deals["3. 牌型概率 (7NT 九张缺Q 砸vs飞)"] = FullDealRecord(
        title="牌型概率：7NT 九张黑桃缺 Q（砸 vs 飞）",
        description=(
            "南北 7NT（双方无局），另一桌 6NT+1 (+1020)。西家首攻 ♣Q。"
            "庄家有 8 墩旁花顶张（3♥+3♦+2♣），黑桃持 AKJ95 对 T842（共 9 张缺 Q），"
            "必须拿满全部 5 墩黑桃才能做成大满贯（经典 Eight Ever, Nine Never 牌型概率问题）。"
        ),
        contract=Contract(
            level=7,
            denom=Denom.NT,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.NONE,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AKJ95.AK2.A32.A2"),
            Seat.NORTH: Hand.from_pbn("T842.Q43.KQ4.K54"),
            Seat.WEST: Hand.from_pbn("Q7.JT98.JT9.QJT9"),
            Seat.EAST: Hand.from_pbn("63.765.8765.8763"),
        },
        play_sequence=tuple(parse_card_sequence("CQ C4 C3 CA")),
        benchmark_ns_score=1020,
        other_table_contract=Contract(
            level=6, denom=Denom.NT, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE
        ),
        notes="理论概率：9 张缺 Q 时 2-2 分布（含单张 Q）砸下约 52%，略高于飞牌（约 48%）。",
    )

    # 4. 短将吃 (Ruffing in the Short Trump Hand) — 4S by South, NV
    deals["4. 短将吃 (4♠ 清将前先在明手将吃)"] = FullDealRecord(
        title="短将吃：4♠ 清将前必须在明手将吃方块",
        description=(
            "南北 4♠（双方无局），另一桌 4♠= (+420)。西家首攻 ♥K。"
            "庄家有 3 墩红心输张和 1 墩方块输张，如果急于连清三轮将牌，将失去在明手（短将牌侧）将吃第 3 轮方块的机会而宕一。"
        ),
        contract=Contract(
            level=4,
            denom=Denom.SPADES,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.NONE,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AKQJ5.Q32.A43.A3"),
            Seat.NORTH: Hand.from_pbn("842.754.K2.K7652"),
            Seat.WEST: Hand.from_pbn("T97.AKJ8.QJ98.Q9"),
            Seat.EAST: Hand.from_pbn("63.T96.T765.JT84"),
        },
        play_sequence=tuple(parse_card_sequence("HK H4 H6 H2 HA H5 H9 H3 HJ H7 HT HQ")),
        benchmark_ns_score=420,
        other_table_contract=Contract(
            level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE
        ),
        notes="第 4 墩庄家赢进 ♥Q 后，必须先兑现 ♦K、♦A 并在明手将吃第 3 轮方块，不可先连拔三轮将牌。",
    )

    # 5. 两面飞牌 Strategy Fusion 案例 (Two-Way Finesse — Strategy Fusion)
    deals["5. 两面飞牌 (6NT Strategy Fusion 偏差案例)"] = FullDealRecord(
        title="Strategy Fusion 典型案例：6NT 两面飞牌",
        description=(
            "南北 6NT（双方有局），另一桌 6NT= (+1440)。西家首攻 ♠J。"
            "庄家有 11 墩顶张，红心持 AJ43 对 KT92（缺 Q8765），属于完全对称的两面飞牌。"
            "真实单明手最优成约率约 50%，但 PIMC+DDS 在每个样本中都知道 ♥Q 的位置并分别选对方向，"
            "从而严重高估成约率与期望 IMP。切换至「一步信息集前瞻」求解模式可在关键猜牌节点显著缓解此偏差。"
        ),
        contract=Contract(
            level=6,
            denom=Denom.NT,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.BOTH,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AK2.AJ43.AK2.AK2"),
            Seat.NORTH: Hand.from_pbn("Q54.KT92.Q54.Q54"),
            Seat.WEST: Hand.from_pbn("JT98.Q87.JT9.JT9"),
            Seat.EAST: Hand.from_pbn("763.65.8763.8763"),
        },
        play_sequence=tuple(parse_card_sequence("SJ S4 S3 SA")),
        benchmark_ns_score=1440,
        other_table_contract=Contract(
            level=6, denom=Denom.NT, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH
        ),
        notes=(
            "理论记录（Strategy Fusion）：单明手最优成约率≈50%；PIMC+DDS 会显著高估。"
            "推进至仅剩红心两面飞牌节点后，对比 PIMC 与「一步信息集前瞻」可直观看到偏差缓解。"
        ),
    )

    # 6. 满贯成约率与期望IMP严格分歧案例 (6NTX Vul vs other table 6NT-3 = -300)
    # South: AKQJ987.AKQ.65.2 (7S + 3H + 1D = 11 top tricks, NO club stopper!)
    # North: 32.5432.AQ43.654
    # Trick 1: W leads HJ, N H2, E H6, S wins HA.
    # Trick 2: S leads D5, W plays D7, North MUST decide:
    #   - DA (safe cash-out for 11 tricks, down 1 = -200 -> +3 IMP vs -300): Make% ~2.7%, E[IMP] ~ +3.42 (BEST!)
    #   - DQ (risky finesse for 12 tricks): Make% ~48.7% (18x higher!), but when DK is in East,
    #     East cashes 5-6 running clubs (down 5-6 = -1400/-1700 -> -15/-16 IMP), so E[IMP] ~ +1.11 (MISTAKE!)
    deals["6. 满贯成约率 vs 期望IMP (6NTX 严格排序分歧)"] = FullDealRecord(
        title="满贯成约率与期望 IMP 严格分歧：6NTX 有局",
        description=(
            "南北 6NTX（双方有局），另一桌 6NT-3 (NS -300)。西家首攻 ♥J 后庄家赢进 ♥A，第 2 墩出 ♦5，"
            "西家跟 ♦7，明手面临 ♦A（安全兑现 11 墩保宕一）与 ♦Q（冒险飞牌搏成约）的抉择。"
            "♦Q 成约率高达 ~49%（远高于 ♦A 的 ~3%），但一旦飞牌失败东家将连拔草花长套导致大宕，"
            "因此 ♦A 的期望 IMP (+3.4) 严格高于 ♦Q (+1.1)——完美展现期望 IMP 与成约率排序相反。"
        ),
        contract=Contract(
            level=6,
            denom=Denom.NT,
            declarer=Seat.SOUTH,
            doubled=DoubledState.DOUBLED,
            vulnerability=Vulnerability.BOTH,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AKQJ987.AKQ.65.2"),
            Seat.NORTH: Hand.from_pbn("32.5432.AQ43.654"),
            Seat.WEST: Hand.from_pbn("T65.JT98.J87.KJT"),
            Seat.EAST: Hand.from_pbn("4.76.KT92.AQ9873"),
        },
        play_sequence=tuple(parse_card_sequence("HJ H2 H6 HA D5 D7")),
        benchmark_ns_score=-300,
        other_table_contract=Contract(
            level=6, denom=Denom.NT, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH
        ),
        notes="经典 IMP 风险控制：♦A 成约率仅 ~3%，但期望 IMP (+3.4) 显著高于成约率 ~49% 的 ♦Q (+1.1)！",
    )

    # 7. 限制性选择原理 (Principle of Restricted Choice) — 4S NV
    # South: AT985.AK2.A32.32 (missing QJ63 in spades, 3 side losers -> need 0 trump losers!)
    # North: K742.654.K54.A54
    # Trick 1: W leads HQ, N H4, E H7, S wins HA.
    # Trick 2: S crosses to DK (D2 D8 DK D7).
    # Trick 3: N leads SK, E S3, S S5, W drops SQ!
    # Trick 4: N leads S2, E follows S6, South (AT98) decides: ST (finesse) vs SA (drop)!
    # Under Uniform prior: SA (~61%) beats ST (~48%).
    # Under RestrictedChoiceWeighter: W dropping SQ from QJ gets likelihood 1/2 vs singleton Q (1.0),
    # flipping optimal play to ST finesse (~64% vs ~48%, +1.7 IMP)!
    deals["7. 限制性选择原理 (4♠ Restricted Choice 飞牌 vs 砸牌)"] = FullDealRecord(
        title="限制性选择原理：4♠ 飞牌 vs 砸牌",
        description=(
            "南北 4♠（双方无局），另一桌 4♠= (+420)。庄家有 3 墩旁花输张，将牌持 AT985 对 K742（缺 QJ63），"
            "必须将牌零输张方能成约。第 3 墩明手拔 ♠K 时西家掉下 ♠Q！第 4 墩明手再出 ♠2，东家跟 ♠6，"
            "庄家须抉择用 ♠T 飞牌还是拔 ♠A 硬砸。"
            "在侧边栏将先验权重模型切换为「限制性选择贝叶斯修正」后，♠T 飞牌的成约率与期望 IMP 将反超 ♠A。"
        ),
        contract=Contract(
            level=4,
            denom=Denom.SPADES,
            declarer=Seat.SOUTH,
            vulnerability=Vulnerability.NONE,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AT985.AK2.A32.32"),
            Seat.NORTH: Hand.from_pbn("K742.654.K54.A54"),
            Seat.WEST: Hand.from_pbn("Q.QJT9.QT98.KQJT"),
            Seat.EAST: Hand.from_pbn("J63.873.J76.9876"),
        },
        play_sequence=tuple(parse_card_sequence("HQ H4 H7 HA D2 D8 DK D7 SK S3 S5 SQ S2 S6")),
        benchmark_ns_score=420,
        other_table_contract=Contract(
            level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.NONE
        ),
        notes="开启「限制性选择贝叶斯修正 (Restricted Choice)」后，西家从 QJ 掉 Q 的似然权重减半，♠T 飞牌成为最优解。",
    )

    return deals
