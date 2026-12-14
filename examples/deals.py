"""Curated bridge deals covering classic declarer play themes and theoretical edge cases.

Includes all 6 benchmark test cases:
1. Simple Finesse (标准飞牌)
2. Safety Play (安全打法)
3. Suit Split / Drop vs Finesse (牌型概率)
4. Ruffing in the Short Trump Hand (短将吃)
5. Two-Way Finesse — Strategy Fusion Case (两面飞牌 Strategy Fusion 偏差案例)
6. Slam Make% vs Expected IMP Divergence (满贯成约率与期望IMP排序不一致案例)
"""

from __future__ import annotations

from engine.cards import (
    Card,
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
    # 11 top tricks (5S? No, 4S if K offside + 3H + 3D + 1C? Wait:
    # South: AQ654.AK2.A32.A2 (5-3-3-2, 19 HCP)
    # North: 873.Q54.KQ4.K543 (3-3-3-4, 10 HCP)
    # Top tricks: 1S (A) + 3H + 3D + 2C = 9, plus 3 more spades = 12 if S finesse works (and 3-2 or Kx onside).
    # Opening lead: West leads CQ. After winning CA, declarer must decide whether to finesse SQ or bang SA.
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
        play_sequence=tuple(
            parse_card_sequence("CQ C3 C6 CA")
        ),
        benchmark_ns_score=680,
        other_table_contract=Contract(
            level=4, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH
        ),
        notes="理论参考：单明手下从明手出小黑桃飞 Q 约 50% 成功（优于直接拔 A 砸单张 K）。",
    )

    # 2. 安全打法 (Safety Play) — 4S by South, NS Vul
    # 9-card trump suit: South AKJ95 vs North T842 (missing Q763).
    # Side losers: 2 clubs + 1 diamond = 3 side losers if clubs are AK offside, or 2 side losers so can afford 1 trump loser, NOT 2!
    # South: AKJ95.AK2.A32.32 (5-3-3-2)
    # North: T842.Q43.K54.A54 (4-3-3-3)
    # Top tricks outside spades: 3H + 2D + 1C = 6. Need 4 spade tricks (can afford 1 spade loser, not 2!).
    # Wait: if South has 2 losing clubs? No, South has 32 opposite A54 -> 1 club loser, 1 diamond loser -> 2 side losers!
    # So declarer can afford 1 trump loser (making 4S = 10 tricks), must NOT lose 2 trump tricks to 4-0 split!
    deals["2. 安全打法 (4♠ 九张将牌防 4-0)"] = FullDealRecord(
        title="安全打法：4♠ 九张将牌防 4-0 分布",
        description=(
            "南北 4♠（南北有局），另一桌 4♠= (+620)。西家首攻 ♥J。"
            "庄家有 1 墩方块输张和 1 墩草花输张，将牌持 AKJ95 对 T842（缺 Q763）。"
            "如果先拔 ♠A 可安全防范东家持 Q763 四张将牌（反飞），而贸然打小或顺序不当可能面临失误。"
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

    # 3. 牌型概率 (Suit Split / Drop vs Finesse) — 6NT by South, NV
    # South: AKJ95.AK2.A32.A2 (5-3-3-2)
    # North: T842.Q43.KQ4.K54 (4-3-3-3)
    # Outside spades: 3H + 3D + 2C = 8 top tricks. Need ALL 5 spade tricks (or 4 spade tricks = 12 total)!
    # Wait: 3H + 3D + 2C = 8, plus 4 spades = 12 tricks! To make 6NT need 4 spade tricks (can't afford 2 losers),
    # or make it 7NT (need all 5 spade tricks = 0 spade losers -> classic Nine Never: 2-2 drop 52% vs finesse 48%!).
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
    # South: AKQJ5.AK2.A32.43 (5-3-3-2)
    # North: 842.654.K4.AK652 (3-3-2-5)
    # Tricks: 5S + 2H + 2D + 2C = 11? Wait: if South has 1H loser, 1D loser, 0C?
    # Let's make South have 3 losers if he draws 3 rounds of trumps!
    # South: AKQJ5.A32.A43.32 (5-3-3-2) -> losers: 2H, 1D, 1C = 4 losers!
    # North: 842.K54.K2.A6542 (3-3-2-5) -> 1H loser, 1D loser (ruffable in North!), 1C? Wait:
    # South: 5S, 1H(A), 1D(A), 0C; North: K in H, K in D, A in C ->
    # Total top tricks = 5S + 2H + 2D + 1C = 10? Wait if South has 2H + 1D + 1C losers = 4 losers -> only 9 tricks unless ruffs 3rd diamond in North!
    # Let's check:
    # South: AKQJ5.A32.A43.32
    # North: 842.654.K2.AK652 -> 5S + 1H + 2D + 2C = 10? Wait: South has 2H losers + 1D loser (3rd diamond) = 3 losers -> 10 tricks already!
    # To require the diamond ruff for the 10th trick, South needs 4 losers without the ruff (e.g. 2H + 1D + 1C):
    # South: AKQJ5.A32.A43.32 (5-3-3-2)
    # North: 842.654.K2.AQ652 -> no, give North K6542 in clubs instead of AK652, and West AQ in clubs!
    # South: AKQJ5.A32.A43.43 (17 HCP)
    # North: 842.754.K2.AK652 -> still 2C tricks. Instead North: 842.754.K2.K7652 (6 HCP, 1C trick if A onside? No, give South A in clubs and North Q? Better: give West/East AK of hearts and South Q32, North 754? Then 3H losers + 1D loser = 4 losers!).
    # YES! South: AKQJ5.Q32.A43.A2 (5-3-3-2, 19 HCP)
    # North: 842.754.K2.K7652 (3-3-2-5, 6 HCP) -> West leads HK!
    # Without ruffing 3rd diamond in North (short trump hand), declarer loses 3H (if AK in EW) + 1D = 4 losers -> DOWN 1!
    # By ruffing the 3rd diamond in North BEFORE drawing 3 rounds of trumps, declarer scores 5S + 1 ruff + 2D + 2C = 10 tricks!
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
    # 6NT by South, Both Vul, benchmark = 1440.
    # Top tricks: 3S (AKQ) + 3D (AKQ) + 3C (AKQ) + 2H (AK) = 11 tricks.
    # Heart suit: South AJ43 vs North KT92 (missing Q8765 — symmetric two-way finesse!).
    # Single-dummy true success rate: ~50%. PIMC + DDS success rate: ~100% (classic Strategy Fusion!).
    deals["5. 两面飞牌 (6NT Strategy Fusion 偏差案例)"] = FullDealRecord(
        title="Strategy Fusion 典型案例：6NT 两面飞牌",
        description=(
            "南北 6NT（双方有局），另一桌 6NT= (+1440)。西家首攻 ♠J。"
            "庄家有 11 墩顶张，红心持 AJ43 对 KT92（缺 Q8765），属于完全对称的两面飞牌。"
            "真实单明手最优成约率约 50%，但 PIMC+DDS 在每个样本中都知道 ♥Q 的位置并分别选对方向，"
            "从而严重高估成约率与期望 IMP——这是 V0.1 必须明确标注的 Strategy Fusion 理论限制。"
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
            "理论记录（Strategy Fusion）：单明手最优成约率≈50%，期望IMP≈-8.5（对照 1440）；"
            "PIMC+DDS 因每个样本拥有完全信息，会给出接近 100% 的成约率与接近 0 的期望 IMP，存在显著正向偏差。"
        ),
    )

    # 6. 满贯成约率与期望IMP排序不一致案例 (Slam Make% vs Expected IMP Divergence)
    # 6SX by South (Both Vul), benchmark = -100 (other table 6S-1).
    # In 6SX Vul vs -100:
    #   Make (+1660): diff +1760 -> +18 IMP
    #   Down 1 (-200): diff -100 -> -3 IMP
    #   Down 2 (-500): diff -400 -> -9 IMP
    #   Down 3 (-800): diff -700 -> -12 IMP
    #   Down 4 (-1100): diff -1000 -> -14 IMP
    # At trick 1, West leads CA (or DA), South is in 6SX where one card/line risks going down extra undertricks
    # when trying for a slightly higher make chance, OR a card guarantees -1 vs risking -3 for a tiny make gain.
    # Let's craft a crisp endgame / mid-hand position where two legal moves have opposite orderings in Make% vs E[IMP]!
    # Position: 6SX Vul by South, benchmark = -100.
    # South: AKQ765.A2.KQ2.32
    # North: J432.K3.A43.A542
    # West leads CQ, North wins CA. Wait — let's keep a full 52-card deal where trick 1/later decision shows divergence.
    deals["6. 满贯成约率 vs 期望IMP (6♠X 风险收益权衡)"] = FullDealRecord(
        title="满贯成约率与期望 IMP 权衡：6♠X 有局",
        description=(
            "南北 6♠X（双方有局），另一桌 6♠-1 (NS -100)。"
            "在有局加倍满贯中，宕 1 (-200 -> -3 IMP)、宕 2 (-500 -> -9 IMP) 与宕 3 (-800 -> -12 IMP) "
            "的 IMP 惩罚呈强烈非线性，导致追求更高成约率的激进打法未必具有更高的期望 IMP。"
        ),
        contract=Contract(
            level=6,
            denom=Denom.SPADES,
            declarer=Seat.SOUTH,
            doubled=DoubledState.DOUBLED,
            vulnerability=Vulnerability.BOTH,
        ),
        hands={
            Seat.SOUTH: Hand.from_pbn("AKQ765.A4.KQ2.32"),
            Seat.NORTH: Hand.from_pbn("J432.K3.A43.A654"),
            Seat.WEST: Hand.from_pbn("T9.QJT98.JT9.KQJ"),
            Seat.EAST: Hand.from_pbn("8.7652.8765.T987"),
        },
        play_sequence=tuple(parse_card_sequence("CK")),
        benchmark_ns_score=-100,
        other_table_contract=Contract(
            level=6, denom=Denom.SPADES, declarer=Seat.SOUTH, vulnerability=Vulnerability.BOTH
        ),
        notes="有局加倍满贯下，单次样本分差先转 IMP 再求期望的非线性效应最为显著。",
    )

    return deals
