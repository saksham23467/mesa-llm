from mesa.model import Model
from mesa.space import MultiGrid

from examples.sugarscrap_g1mt.actions import propose_trade
from examples.sugarscrap_g1mt.agents import Trader
from mesa_llm.reasoning.react import ReActReasoning


class TradeTestModel(Model):
    def __init__(self):
        super().__init__()
        self.grid = MultiGrid(10, 10, torus=False)


def make_trader(model, pos, sugar, spice, metabolism_sugar, metabolism_spice):
    trader = Trader(
        model=model,
        reasoning=ReActReasoning,
        llm_model="openai/test",
        system_prompt="",
        vision=2,
        internal_state=None,
        step_prompt="",
        sugar=sugar,
        spice=spice,
        metabolism_sugar=metabolism_sugar,
        metabolism_spice=metabolism_spice,
    )
    model.grid.place_agent(trader, pos)
    return trader


def test_propose_trade_rejects_non_adjacent_trader():
    model = TradeTestModel()
    proposer = make_trader(model, (0, 0), 80, 20, 2, 1)
    distant = make_trader(model, (7, 7), 20, 80, 1, 2)

    result = propose_trade(proposer, distant.unique_id, 5, 5)

    assert "not a neighbor" in result
    assert (proposer.sugar, proposer.spice) == (80, 20)
    assert (distant.sugar, distant.spice) == (20, 80)

    model.grid.move_agent(distant, (1, 1))
    result = propose_trade(proposer, distant.unique_id, 5, 5)

    assert "traded" in result
    assert (proposer.sugar, proposer.spice) == (75, 25)
    assert (distant.sugar, distant.spice) == (25, 75)
