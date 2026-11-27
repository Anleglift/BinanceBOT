"""Offline tests. No Binance requests or real database connections are made.
Run: python test_realtime_v9.py (requires numpy, requests, websockets, python-dotenv).
"""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from contextlib import asynccontextmanager
from decimal import Decimal as D
from unittest.mock import AsyncMock, patch
import numpy as np

# asyncpg is not needed by these simulated connection tests.
if importlib.util.find_spec('asyncpg') is None:
    sys.modules['asyncpg'] = types.ModuleType('asyncpg')
path = Path(__file__).with_name('RealTimeStats_v9.py')
if not path.exists():
    path = Path(__file__).with_name('RealTimeStats.py')
spec = importlib.util.spec_from_file_location('bot_under_test', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Bot = module.BinanceBOT

class FakeConnection:
    def __init__(self, order, state):
        self.order, self.state = copy.deepcopy(order), copy.deepcopy(state)
        self.trades = []
        self.fail_commit = False
    @asynccontextmanager
    async def transaction(self):
        snapshot = copy.deepcopy((self.order, self.state, self.trades))
        try:
            yield
            if self.fail_commit:
                raise RuntimeError('simulated rollback at commit')
        except BaseException:
            self.order, self.state, self.trades = snapshot
            raise
    async def fetchrow(self, sql, *args):
        if 'FROM order_journal' in sql:
            return copy.deepcopy(self.order)
        if 'FROM coin_state' in sql:
            return copy.deepcopy(self.state)
        raise AssertionError(sql)
    async def fetch(self, sql):
        return [copy.deepcopy(self.order)] if self.order['status'] in ('PENDING','RECONCILE') else []
    async def execute(self, sql, *args):
        if 'INSERT INTO executed_trades' in sql:
            if self.trades:
                raise RuntimeError('duplicate order')
            self.trades.append(args)
            return 'INSERT 0 1'
        if 'UPDATE coin_state SET phase=' in sql:
            keys = ('phase','shares','invested_money','reference','lowest','highest','reconciliation_required')
            self.state.update(zip(keys, args[1:]))
            self.state['pending_action'] = 0
        elif 'UPDATE coin_state SET pending_action=0' in sql:
            self.state.update(pending_action=0,reconciliation_required=False)
        elif "UPDATE order_journal SET status='APPLIED'" in sql:
            self.order.update(status='APPLIED',exchange_status=args[1],binance_order_id=args[2],response=args[3])
        elif "UPDATE order_journal SET status='REJECTED'" in sql:
            self.order.update(status='REJECTED',last_error=args[1],response=args[2])
        else:
            raise AssertionError(sql)
        return 'UPDATE 1'

class FakePool:
    def __init__(self, con): self.con=con
    @asynccontextmanager
    async def acquire(self): yield self.con

def fixture(side='BUY', status='FILLED', qty='2', quote='100', fee='0.002', fee_asset='SOL'):
    bot=Bot.__new__(Bot)
    bot.size=1
    bot.id_to_symbol={0:'SOLUSDC'}
    bot.step_sizes={'SOLUSDC':D('0.001')}
    bot.lot_step_sizes=bot.step_sizes.copy()
    bot.phase=np.array([1 if side=='BUY' else 2],dtype=np.int8)
    bot.shares=np.array([0.0 if side=='BUY' else 2.0004])
    bot.invested_money=np.array([0.0 if side=='BUY' else 100.0])
    bot.reference=np.array([55.0]);bot.lowest=np.array([45.0]);bot.highest=np.array([55.0])
    bot.pending_action=np.array([1 if side=='BUY' else 2]);bot.reconciliation_required=np.array([False])
    bot.money_to_invest=np.array([100.0]);bot.execution_halted=False;bot.orders_enabled=False
    state=dict(phase=int(bot.phase[0]), shares=D(str(bot.shares[0])), invested_money=D(str(bot.invested_money[0])),reference=55.0,lowest=45.0,highest=55.0,pending_action=int(bot.pending_action[0]),reconciliation_required=False)
    checkpoint={k:str(state[k]) for k in ('phase','shares','invested_money','reference','lowest','highest')}
    order=dict(client_order_id='abc123',coin_id=0,symbol='SOLUSDC',side=side,strategy_config_id=42,requested_quote_qty=D('100') if side=='BUY' else None,requested_quantity=D('2') if side=='SELL' else None,status='PENDING',binance_order_id=None,response=None,pre_state=json.dumps(checkpoint))
    fill=dict(qty=qty,price='50',commission=fee,commissionAsset=fee_asset)
    response=dict(symbol='SOLUSDC',side=side,type='MARKET',clientOrderId='abc123',orderId=123,status=status,executedQty=qty,cummulativeQuoteQty=quote,transactTime=1700000000000,fills=[fill])
    con=FakeConnection(order,state)
    bot.db_pool=FakePool(con)
    return bot,con,response

class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_buy_base_fee(self):
        b,c,r=fixture()
        self.assertTrue(await b.ApplyExecution(c,'abc123',r))
        self.assertEqual(c.state['shares'],D('1.998'))
        self.assertEqual(c.state['invested_money'],D('100'))
        self.assertEqual(b.phase[0],2); self.assertEqual(b.pending_action[0],0)
        self.assertEqual(c.order['status'],'APPLIED')
    async def test_buy_quote_fee(self):
        b,c,r=fixture(fee='0.1',fee_asset='USDC')
        await b.ApplyExecution(c,'abc123',r)
        self.assertEqual(c.state['shares'],D('2'))
        self.assertEqual(c.state['invested_money'],D('100.1'))
    async def test_sell_dust_and_net_pnl(self):
        b,c,r=fixture('SELL',fee='0.1',fee_asset='USDC')
        await b.ApplyExecution(c,'abc123',r)
        self.assertEqual(c.state['shares'],0);self.assertEqual(c.state['phase'],0)
        self.assertEqual(c.trades[0][13],D('-0.1'));self.assertEqual(c.trades[0][14],D('0.0004'))
    async def test_partial_terminal_sell(self):
        b,c,r=fixture('SELL','EXPIRED',qty='1',quote='50',fee='0.05',fee_asset='USDC')
        await b.ApplyExecution(c,'abc123',r)
        self.assertEqual(c.state['shares'],D('1.0004'))
        self.assertTrue(c.state['reconciliation_required']);self.assertTrue(b.execution_halted)
        self.assertEqual(c.order['status'],'APPLIED')
    async def test_partial_terminal_buy(self):
        b,c,r=fixture('BUY','EXPIRED',qty='1',quote='50',fee='0.001')
        await b.ApplyExecution(c,'abc123',r)
        self.assertEqual(c.state['shares'],D('.999'));self.assertEqual(c.state['invested_money'],D('50'))
    async def test_nonterminal_not_applied(self):
        b,c,r=fixture(status='PARTIALLY_FILLED')
        with self.assertRaises(RuntimeError): await b.ApplyExecution(c,'abc123',r)
        self.assertFalse(c.trades);self.assertEqual(b.phase[0],1)
    async def test_commit_failure_no_memory_mutation(self):
        b,c,r=fixture();c.fail_commit=True
        with self.assertRaises(RuntimeError): await b.ApplyExecution(c,'abc123',r)
        self.assertEqual(c.order['status'],'PENDING');self.assertEqual(c.state['phase'],1)
        self.assertEqual(b.phase[0],1);self.assertEqual(b.pending_action[0],1);self.assertFalse(c.trades)
    async def test_duplicate_application(self):
        b,c,r=fixture();await b.ApplyExecution(c,'abc123',r)
        self.assertFalse(await b.ApplyExecution(c,'abc123',r));self.assertEqual(len(c.trades),1)
    async def test_checkpoint_mismatch(self):
        b,c,r=fixture();c.state['shares']=D('1')
        with self.assertRaises(RuntimeError): await b.ApplyExecution(c,'abc123',r)
        self.assertFalse(c.trades)
    async def test_mismatching_identity(self):
        b,c,r=fixture();r['clientOrderId']='other'
        with self.assertRaises(RuntimeError): await b.ApplyExecution(c,'abc123',r)
    async def test_missing_fills(self):
        b,c,r=fixture();r['fills'][0]['qty']='1'
        with self.assertRaises(RuntimeError): await b.ApplyExecution(c,'abc123',r)
    async def test_local_cancel(self):
        b,c,r=fixture();await b.FinalizeNoExecution(c,'abc123','Expired before submission')
        self.assertEqual(c.order['status'],'REJECTED');self.assertEqual(c.state['pending_action'],0)
        self.assertEqual(b.pending_action[0],0);self.assertFalse(c.trades)
    async def test_local_cancel_cannot_clear_saved_response(self):
        b,c,r=fixture();c.order['response']=json.dumps(r)
        with self.assertRaises(RuntimeError): await b.FinalizeNoExecution(c,'abc123','Expired')
    async def test_confirmed_zero_fill(self):
        b,c,r=fixture(status='EXPIRED',qty='0',quote='0');r['fills']=[]
        await b.FinalizeNoExecution(c,'abc123','Zero fill',r)
        self.assertEqual(c.order['status'],'REJECTED')
    async def test_rejection_classification(self):
        b,c,r=fixture(); self.assertTrue(b.DefinitiveRejection({'http_status':400,'error':{'code':-1013}}))
        for status,code in [(504,-1007),(500,-1013),(400,-2010),(400,-1007),(429,-1003)]:
            self.assertFalse(b.DefinitiveRejection({'http_status':status,'error':{'code':code}}))
    async def test_disabled_submission(self):
        b,c,r=fixture()
        with patch.object(module.requests,'post') as post:
            with self.assertRaises(RuntimeError): await b.TradeRequest('SOLUSDC','BUY',0,quote_qty=D('100'),client_order_id='abc123')
            post.assert_not_called()
    async def test_recovery_terminal_with_fills(self):
        b,c,r=fixture();c.order['status']='RECONCILE'
        r.pop('fills');r.pop('transactTime')
        b.QueryOrder=AsyncMock(return_value=r)
        b.QueryOrderTrades=AsyncMock(return_value=[dict(id=11,qty='2',quoteQty='100',commission='0.002',commissionAsset='SOL',isBuyer=True,time=1700000000000)])
        b.TradeRequest=AsyncMock()
        await b.RecoverPendingOrders(c)
        self.assertEqual(c.order['status'],'APPLIED');self.assertEqual(c.state['shares'],D('1.998'))
        b.TradeRequest.assert_not_called()
    async def test_recovery_not_found_retained(self):
        b,c,r=fixture();b.QueryOrder=AsyncMock(side_effect=RuntimeError('not found'))
        b.TradeRequest=AsyncMock();await b.RecoverPendingOrders(c)
        self.assertEqual(c.order['status'],'PENDING');self.assertTrue(b.reconciliation_required[0]);b.TradeRequest.assert_not_called()
    async def test_legacy_recovery_refused(self):
        b,c,r=fixture();c.order['pre_state']=None;b.QueryOrder=AsyncMock()
        await b.RecoverPendingOrders(c);self.assertEqual(c.order['status'],'PENDING');b.QueryOrder.assert_not_called()
    async def test_third_asset_commission_flag(self):
        b,c,r=fixture(fee='0.0001',fee_asset='BNB');await b.ApplyExecution(c,'abc123',r)
        self.assertTrue(c.trades[0][15]);self.assertEqual(c.state['invested_money'],D('100'))
    async def test_market_filters(self):
        b,c,r=fixture();b.symbol_info={'SOLUSDC':dict(status='TRADING',isSpotTradingAllowed=True,orderTypes=['MARKET'],quoteOrderQtyMarketAllowed=True,filters=[dict(filterType='LOT_SIZE',minQty='0.001',maxQty='100',stepSize='0.001'),dict(filterType='MARKET_LOT_SIZE',minQty='0.001',maxQty='10',stepSize='0.002'),dict(filterType='MIN_NOTIONAL',applyToMarket=True,minNotional='5')])}
        b.PreflightOrder('SOLUSDC','BUY',D('100'),D('50'))
        b.PreflightOrder('SOLUSDC','SELL',D('2'),D('50'))
        for side,amount in [('BUY','1'),('SELL','2.001'),('SELL','11')]:
            with self.assertRaises(ValueError): b.PreflightOrder('SOLUSDC',side,D(amount),D('50'))

    def prepare_queued_buy(self):
        b,c,r=fixture()
        b.orders_enabled=True
        b.active=np.array([True]);b.strategy_config_id=42;b.free_funds=100.0
        b.current_price=np.array([50.0]);b.symbol_info={'SOLUSDC':{'quoteAssetPrecision':4}}
        b.MoneyRequest=AsyncMock(return_value=True)
        b.PreflightOrder=lambda *args: None
        b.CreateOrderIntent=AsyncMock();b.TradeRequest=AsyncMock(return_value=r)
        b.MarkOrderForReconciliation=AsyncMock()
        data=dict(action='BUY',coin=0,quote_qty=100.00009,price=50.0,strategy_config_id=42,signal_second=0)
        return b,c,r,data
    async def test_stale_after_intent_cancels_without_post(self):
        b,c,r,data=self.prepare_queued_buy()
        b.IsSignalFresh=unittest.mock.Mock(side_effect=[True,True,False])
        b.FinalizeNoExecution=AsyncMock()
        await b.ExecuteOrder(data)
        b.CreateOrderIntent.assert_awaited_once();b.FinalizeNoExecution.assert_awaited_once()
        b.TradeRequest.assert_not_called();self.assertEqual(data['quote_qty'],D('100.0000'))
    async def test_network_timeout_preserves_intent(self):
        b,c,r,data=self.prepare_queued_buy();b.IsSignalFresh=lambda data:True
        b.TradeRequest=AsyncMock(side_effect=TimeoutError())
        await b.ExecuteOrder(data)
        b.CreateOrderIntent.assert_awaited_once();b.MarkOrderForReconciliation.assert_awaited_once()
        self.assertEqual(b.pending_action[0],1)
    async def test_stale_before_intent_no_db_or_order(self):
        b,c,r,data=self.prepare_queued_buy();b.IsSignalFresh=lambda data:False
        await b.ExecuteOrder(data)
        b.CreateOrderIntent.assert_not_called();b.TradeRequest.assert_not_called()
        self.assertEqual(b.pending_action[0],0)

if __name__=='__main__': unittest.main(verbosity=2)
