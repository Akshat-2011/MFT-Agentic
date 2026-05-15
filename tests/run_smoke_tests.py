import sys
# Monkey-patch distutils for pandas_datareader compatibility on Python 3.12+
class LooseVersion:
    def __init__(self, vstring):
        self.vstring = str(vstring)
        self.version = [int(x) if x.isdigit() else x for x in self.vstring.replace('-', '.').split('.')]
    def __ge__(self, other):
        return self.version >= other.version
    def __gt__(self, other):
        return self.version > other.version
    def __le__(self, other):
        return self.version <= other.version
    def __lt__(self, other):
        return self.version < other.version
    def __eq__(self, other):
        return self.version == other.version

import types
distutils_mod = types.ModuleType('distutils')
distutils_version_mod = types.ModuleType('distutils.version')
distutils_version_mod.LooseVersion = LooseVersion
sys.modules['distutils'] = distutils_mod
sys.modules['distutils.version'] = distutils_version_mod

sys.path.insert(0, r'C:\Users\Akshat\Desktop\MFT-Agentic')
sys.path.insert(0, r'C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Lib\site-packages')

# Test 1
from core.state import ResearchPlan
plan = ResearchPlan(theme='test', target_pairs=['EURUSD'])
assert plan.theme == 'test'
assert plan.target_pairs == ['EURUSD']
print('test_research_plan_model PASS')

# Test 2
from core.state import PipelineResult
result = PipelineResult(hypothesis={'title': 'test'})
assert result.hypothesis['title'] == 'test'
print('test_pipeline_result_model PASS')

# Test 3
from backtest_runner.sandbox import run_backtest
out = run_backtest('results = {"sharpe_ratio": 1.2}')
assert out['success']
assert out['results']['sharpe_ratio'] == 1.2
print('test_backtest_sandbox PASS')

# Test 4
from core.state import Hypothesis
h = Hypothesis(
    title='Test',
    rationale='Test rationale',
    supporting_evidence=['ev1'],
    currency_pairs=['EURUSD=X'],
    signal_horizon='hours',
    confidence=0.5,
)
assert h.confidence == 0.5
print('test_hypothesis_validation PASS')

# Test 5
from core.state import StrategySpec
spec = StrategySpec(
    name='Test',
    pair='EURUSD',
    signal_type='momentum',
    entry_condition='Close > SMA(20)',
    exit_condition='Close < SMA(20)',
    stop_loss='20 pips',
    position_sizing='fixed',
    trading_sessions=['London'],
    trading_hours_utc=['07:00-09:00'],
    lookback_window='20 bars',
    max_hold_period='4 hours',
)
assert spec.pair == 'EURUSD'
print('test_strategy_spec_validation PASS')

# Test 6
from graph.builder import build_graph
g = build_graph()
assert g is not None
print('test_graph_compiles PASS')

# Test 7
from graph.subgraph import build_pipeline_subgraph
sg = build_pipeline_subgraph()
assert sg is not None
print('test_subgraph_compiles PASS')

print('\nAll smoke tests passed!')
