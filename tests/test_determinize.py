"""Tests of the look-ahead determinization in oracle/value_agent.py (hidden cards and the headline peek).

    python -m pytest tests -q        # from the ts-eval root, needs torch; about 1 to 2 minutes
Runs on the games engine (third_party/ts-env) unless TS_ENV_DIR / TS_ENV_TASK say otherwise (oracle/tsenv.py).
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ORACLE = Path(__file__).resolve().parents[1] / 'oracle'
sys.path.insert(0, str(ORACLE))
import value_agent as va  # noqa: E402  (imports tsenv first, which selects the engine)
from twilight import Game, Side  # noqa: E402
from twilight.data import CARDS  # noqa: E402
from twilight.decisions import DecisionType  # noqa: E402
from twilight.encode import encode, flatten  # noqa: E402
from twilight.enums import Phase  # noqa: E402
from twilight.observe import observe  # noqa: E402
from baselines import GreedyAgent  # noqa: E402

VALUE = ORACLE / 'value.pt'
needs_v = pytest.mark.skipif(not VALUE.exists(), reason='oracle/value.pt not present')
CFG = dict(dice='expect', k=4, completer='hashed', salt='test')


def to_usa_headline(seed: int, ussr_pick: int) -> Game:
    """Greedy play up to the USSR's turn-1 headline, the USSR headlines option `ussr_pick`, stop at the USA's."""
    g = Game(seed=seed); greedy = GreedyAgent(seed=0)
    while not (g.decision.type is DecisionType.HEADLINE and g.decision.player is Side.USSR):
        g.step(greedy.act(g, g.decision)[0])
    g.step(g.decision.options[ussr_pick])
    assert g.decision.type is DecisionType.HEADLINE and g.decision.player is Side.USA
    return g


def greedy_positions(seed: int, every: int = 7, limit: int = 400, clone: bool = True):
    """A clone of a greedy self-play game every `every` steps (the live game itself with clone=False)."""
    g = Game(seed=seed); agents = {s: GreedyAgent(seed=seed + int(s)) for s in Side}
    n = 0
    while g.decision is not None and n < limit:
        if n % every == 0:
            yield g.clone() if clone else g
        g.step(agents[g.decision.player].act(g, g.decision)[0]); n += 1


def _view(game: Game, side: Side):
    return flatten(encode(observe(game.state, side, game.decision)))


def _cards(game: Game) -> Counter:
    st = game.state
    return Counter(st.hands[0] + st.hands[1] + st.deck + st.discard + st.removed
                   + [c for c in st.headline.values() if c])


# --------------------------------------------------------------------------- determinize() on its own

@pytest.mark.parametrize('seed', [11, 12, 13])
def test_pool_is_the_observers_unseen_set_and_view_is_unchanged(seed):
    """determinize only moves cards inside Observation.unseen and leaves the observer's view bit-identical."""
    checked = 0
    for g in greedy_positions(seed):
        mover = g.decision.player
        unseen = set(observe(g.state, mover, g.decision).unseen)
        hl = va.peeked_headline(g, mover)
        hidden = set(g.state.hands[mover.opponent] + g.state.deck + ([hl] if hl else []))
        # unseen = the hidden cards the observer does not know about, plus revealed headlines still to resolve
        revealed = {c for c in g.state.headline.values() if c} - ({hl} if hl else set())
        assert unseen - hidden <= revealed
        known_hidden = hidden - unseen  # e.g. Missile Envy: in the opponent's hand and face up in play
        assert all(c in g.state.effects or c in g.state.transit for c in known_hidden), known_hidden
        positions = {c: ('hand', 'deck')[c in g.state.deck] for c in known_hidden}
        before_view, before_cards = _view(g, mover), _cards(g)
        sizes = (len(g.state.hands[mover.opponent]), len(g.state.deck))
        va.determinize(g, mover, random.Random(seed))
        assert np.array_equal(_view(g, mover), before_view)
        assert _cards(g) == before_cards
        assert (len(g.state.hands[mover.opponent]), len(g.state.deck)) == sizes
        assert {c: ('hand', 'deck')[c in g.state.deck] for c in known_hidden} == positions
        checked += 1
    assert checked > 20


def test_headline_draw_ignores_the_real_card():
    """Same deal, the USSR headlines two different cards: the USA's determinized clones are identical."""
    ga, gb = to_usa_headline(1, 0), to_usa_headline(1, 1)
    assert va.peeked_headline(ga, Side.USA) != va.peeked_headline(gb, Side.USA)
    for j in range(8):
        ca, cb = ga.clone(), gb.clone()
        ha = va.determinize(ca, Side.USA, random.Random(j)); hb = va.determinize(cb, Side.USA, random.Random(j))
        assert ha == hb and CARDS[ha].can_headline
        assert sorted(ca.state.hands[Side.USSR]) == sorted(cb.state.hands[Side.USSR])
        assert ca.state.deck == cb.state.deck


def test_no_resampling_for_first_chooser_or_with_man_in_earth_orbit():
    g = Game(seed=5); greedy = GreedyAgent(seed=0)
    while not (g.decision.type is DecisionType.HEADLINE and g.decision.player is Side.USSR):
        g.step(greedy.act(g, g.decision)[0])
    assert va.peeked_headline(g, Side.USSR) is None  # nothing chosen yet
    g2 = to_usa_headline(5, 0)
    assert va.peeked_headline(g2, Side.USA) is not None
    g2.state.space_race[Side.USA] = 4  # Man in Earth Orbit: the USA may see the USSR headline first
    assert va.peeked_headline(g2, Side.USA) is None
    real = g2.state.headline[int(Side.USSR)]
    assert va.determinize(g2, Side.USA, random.Random(0)) is None and g2.state.headline[int(Side.USSR)] == real


def test_scoring_cards_stay_out_of_a_finished_opponents_hand():
    """With no action round left, the opponent never gets a scoring card it would lose the game by holding."""
    found = 0
    for seed in range(20, 40):
        for g in greedy_positions(seed, every=1, limit=300, clone=False):
            st = g.state; mover = g.decision.player
            left = va.opponent_rounds_left(st, mover)
            if st.phase is not Phase.ACTION_ROUND or left is None or left > 0 or not st.hands[mover.opponent]:
                continue
            if not any(CARDS[c].is_scoring for c in st.deck):
                continue
            for j in range(10):
                c = g.clone(); va.determinize(c, mover, random.Random(j))
                assert not any(CARDS[x].is_scoring for x in c.state.hands[mover.opponent])
            found += 1
            break
        if found >= 3:
            break
    assert found >= 1


# --------------------------------------------------------------------------- the agent

@needs_v
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_option_values_do_not_see_the_opponents_headline(seed):
    """Swapping the opponent's chosen headline does not change the option values (it did with hidden='peek')."""
    ga, gb = to_usa_headline(seed, 0), to_usa_headline(seed, 1)
    fixed = va.ValueGreedyAgent(str(VALUE), **CFG)
    assert fixed.hidden == 'sample'
    va_, vb_ = fixed.option_values(ga, ga.decision), fixed.option_values(gb, gb.decision)
    assert np.array_equal(va_, vb_)
    assert all(fl[2] for fl in fixed.last_flags)  # every headline option is averaged over sampled headlines
    peek = va.ValueGreedyAgent(str(VALUE), **CFG, hidden='peek')
    assert not np.array_equal(peek.option_values(ga, ga.decision), peek.option_values(gb, gb.decision))


@needs_v
def test_reproducible_across_agents_and_call_order():
    ga, gb = to_usa_headline(2, 0), to_usa_headline(2, 1)
    a1 = va.ValueGreedyAgent(str(VALUE), **CFG); a2 = va.ValueGreedyAgent(str(VALUE), **CFG)
    x1 = a1.option_values(ga, ga.decision)
    a2.option_values(gb, gb.decision)  # a different call first: no state may carry over
    x2 = a2.option_values(ga, ga.decision)
    assert np.array_equal(x1, x2)
    positions = list(greedy_positions(4, every=23, limit=300))
    r1 = [a1.option_values(g, g.decision) for g in positions]
    r2 = [a2.option_values(g, g.decision) for g in reversed(positions)][::-1]
    assert all(np.array_equal(p, q) for p, q in zip(r1, r2))


@needs_v
@pytest.mark.parametrize('dice', ['independent', 'expect'])
def test_options_that_touch_no_unseen_card_are_unchanged(dice):
    """Away from the E3 headline, an option whose look-ahead moves no unseen card into view (and, with expect,
    is not resampled for dice or completer ties) has exactly the value the hidden='peek' agent gives it."""
    cfg = dict(CFG, dice=dice)
    samp = va.ValueGreedyAgent(str(VALUE), **cfg); peek = va.ValueGreedyAgent(str(VALUE), **cfg, hidden='peek')
    same = touched = 0
    for seed in (6,):
        for g in greedy_positions(seed, every=11, limit=400):
            d = g.decision
            if len(d.options) < 2 or va.peeked_headline(g, d.player) is not None:
                continue
            vs, flags = samp.option_values(g, d), list(samp.last_flags)
            vp = peek.option_values(g, d)
            for i, (rng, tie, hid) in enumerate(flags):
                single = dice == 'independent' or not (rng or tie)
                if not hid and single:
                    assert vs[i] == vp[i], (seed, len(g.history), d.options[i].key)
                    same += 1
                touched += hid
    assert same > 30


@needs_v
def test_an_option_that_reveals_the_hand_is_averaged():
    """Playing CIA Created shows the mover the opponent's hand: with hidden='sample' that hand is a sampled one,
    so the option is flagged and averaged over the k determinizations."""
    agent = va.ValueGreedyAgent(str(VALUE), **CFG)
    for seed in range(40, 80):
        for g in greedy_positions(seed, every=1, limit=250, clone=False):
            d = g.decision
            if d.type is not DecisionType.PLAY_CARD or d.player is not Side.USA:
                continue
            opts = [a for a in d.options if a.key == 'card:CIA Created']
            if not opts:
                continue
            g = g.clone()
            agent.option_values(g, d, opts)
            assert agent.last_flags[0][2]
            return
    pytest.skip('no USA play_card decision with CIA Created found')


@needs_v
def test_headline_samples_are_stratified_over_the_candidates():
    """With k >= n candidates every candidate headline is used, each the same number of times (up to one)."""
    g = to_usa_headline(1, 0)
    cands = va.headline_candidates(g, Side.USA)
    assert va.peeked_headline(g, Side.USA) in cands and all(CARDS[c].can_headline for c in cands)
    agent = va.ValueGreedyAgent(str(VALUE), **dict(CFG, k=len(cands) + 3))
    seen = Counter()
    orig = agent._eval_option

    def spy(game, a, mover, dice_seed, comp_seed, hidden_seed=None, headline=None):
        seen[headline] += 1
        return orig(game, a, mover, dice_seed, comp_seed, hidden_seed, headline)
    agent._eval_option = spy
    opts = list(g.decision.options)[:1]
    agent.option_values(g, g.decision, opts)
    assert set(seen) == set(cands) and max(seen.values()) - min(seen.values()) <= 1
