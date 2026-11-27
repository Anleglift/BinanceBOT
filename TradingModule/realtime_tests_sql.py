"""Real PostgreSQL integration checks for RealTimeStats v9, with NO exchange I/O.
Requires asyncpg and the bot's normal Python dependencies. Use a disposable
PostgreSQL database named binancebot_test and a user allowed to create schemas.
Set BOT_TEST_DATABASE_URL explicitly. Never use your production database.
"""
import asyncio
import importlib.util
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from uuid import uuid4
from unittest.mock import AsyncMock, patch

import asyncpg
import numpy as np

HERE = Path(__file__).resolve().parent
BOT_FILE = next((p for p in (HERE/'RealTimeStats.py', HERE/'RealTimeStats_v9.py') if p.is_file()), None)
SCHEMA_FILE = next((p for p in (HERE/'Database'/'schema.sql', HERE/'schema_v9.sql', HERE/'schema.sql') if p.is_file()), None)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_bot():
    if BOT_FILE is None or SCHEMA_FILE is None:
        raise RuntimeError('Place script beside RealTimeStats.py (or RealTimeStats_v9.py) and schema_v9.sql or Database/schema.sql')
    spec = importlib.util.spec_from_file_location('v9_under_test', BOT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_bot(module, pool, phase=1, shares='0', cost='0'):
    # Deliberately never call __init__, Start, Streams or MoneyRequest.
    b = module.BinanceBOT.__new__(module.BinanceBOT)
    b.db_pool = pool
    b.size = 1
    b.id_to_symbol = {0: 'SOLUSDC'}
    b.step_sizes = {'SOLUSDC': D('0.001')}
    b.lot_step_sizes = b.step_sizes.copy()
    b.phase = np.array([phase], dtype=np.int8)
    b.shares = np.array([float(shares)])
    b.invested_money = np.array([float(cost)])
    b.reference = np.array([55.0]); b.lowest = np.array([45.0]); b.highest = np.array([55.0])
    b.market_reference = np.array([55.0]); b.market_lowest = np.array([45.0])
    b.current_price = np.array([50.0]); b.crashing = np.array([False])
    b.pending_action = np.array([1 if phase == 1 else 2], dtype=np.int8)
    b.reconciliation_required = np.array([False]); b.money_to_invest = np.array([100.0 if phase == 1 else 0.0])
    b.account_shares = np.array([float(shares)]); b.account_free_shares = b.account_shares.copy()
    b.account_synced_at = datetime.now(timezone.utc)
    b.execution_halted = False; b.account_sync_ok = True; b.orders_enabled = False
    b.TradeRequest = AsyncMock(side_effect=AssertionError('Exchange submission forbidden'))
    return b


async def seed(pool, phase=1, shares='0', cost='0'):
    async with pool.acquire() as con:
        # All names resolve exclusively in the unique test schema.
        await con.execute('TRUNCATE order_journal, executed_trades, coin_state, coins RESTART IDENTITY')
        await con.execute("INSERT INTO coins(id,regime_id,strategy_config_id,symbol,active) VALUES(0,1,1,'SOLUSDC',TRUE)")
        await con.execute('''INSERT INTO coin_state(coin_id,phase,shares,invested_money,reference,lowest,highest,money_to_invest)
            VALUES(0,$1,$2,$3,55,45,55,100)''', phase,D(shares),D(cost))


def data(side='BUY', qty='2'):
    result = dict(action=side,coin=0,price=50.0,strategy_config_id=1)
    result['quote_qty' if side=='BUY' else 'quantity'] = D('100' if side=='BUY' else qty)
    return result


def fill(cid, side='BUY', order_id=123, qty='2', quote='100', fee='0.002', asset='SOL', status='FILLED'):
    return dict(symbol='SOLUSDC',side=side,type='MARKET',clientOrderId=cid,orderId=order_id,
        status=status,executedQty=qty,cummulativeQuoteQty=quote,transactTime=1700000000000,
        fills=[dict(qty=qty,price=str(D(quote)/D(qty)),commission=fee,commissionAsset=asset)])


async def snapshot(con, cid):
    s = await con.fetchrow('SELECT * FROM coin_state WHERE coin_id=0')
    j = await con.fetchrow('SELECT * FROM order_journal WHERE client_order_id=$1',cid)
    t = await con.fetch('SELECT * FROM executed_trades ORDER BY id')
    return s,j,t


async def run_cases(module, pool):
    await seed(pool)
    b=make_bot(module,pool); cid=uuid4().hex; r=fill(cid)
    await b.CreateOrderIntent(data(),'SOLUSDC',cid)
    async with pool.acquire() as con:
        s,j,t=await snapshot(con,cid)
        require(s['pending_action']==1 and j['status']=='PENDING' and j['pre_state'] is not None and not t,'Intent not durable')
    print('PASS 1: committed order intent and pre-state checkpoint')
    await b.SaveOrderResponse(cid,r)
    async with pool.acquire() as con:
        require(await b.ApplyExecution(con,cid,r),'BUY not applied')
        s,j,t=await snapshot(con,cid)
        require(s['phase']==2 and s['shares']==D('1.998') and s['invested_money']==D('100') and s['pending_action']==0,'BUY accounting')
        require(j['status']=='APPLIED' and len(t)==1 and t[0]['client_order_id']==cid,'BUY journal/ledger')
        require(b.phase[0]==2 and b.pending_action[0]==0,'BUY memory not updated')
    print('PASS 2: full BUY, commission and journal committed to real PostgreSQL')
    async with pool.acquire() as con:
        require(not await b.ApplyExecution(con,cid,r),'Repeated BUY applied')
        require(await con.fetchval('SELECT COUNT(*) FROM executed_trades')==1,'Duplicate ledger entry')
    print('PASS 3: repeated application does not duplicate holdings or history')
    # SELL the same position, using the existing database cost basis.
    b.pending_action[0]=2; b.account_shares[0]=1.998; b.account_free_shares[0]=1.998
    sid=uuid4().hex; sr=fill(sid,'SELL',124,'1.998','109.89','0.1','USDC')
    await b.CreateOrderIntent(data('SELL','1.998'),'SOLUSDC',sid)
    await b.SaveOrderResponse(sid,sr)
    async with pool.acquire() as con:
        require(await b.ApplyExecution(con,sid,sr),'SELL not applied')
        s,j,t=await snapshot(con,sid)
        require(s['phase']==0 and s['shares']==0 and s['invested_money']==0 and s['pending_action']==0,'SELL accounting')
        require(j['status']=='APPLIED' and len(t)==2 and t[-1]['cost_basis_released']==D('100') and t[-1]['realized_pnl_before_third_asset_fees']==D('9.79'),'SELL realized PNL')
    print('PASS 4: full SELL releases cost basis and records net quote PNL')
    # Force a real DB error AFTER execution insert and position UPDATE.
    await seed(pool); b=make_bot(module,pool); cid=uuid4().hex; r=fill(cid)
    await b.CreateOrderIntent(data(),'SOLUSDC',cid); await b.SaveOrderResponse(cid,r)
    async with pool.acquire() as con:
        await con.execute("""CREATE FUNCTION fail_apply() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
            IF NEW.status='APPLIED' THEN RAISE EXCEPTION 'intentional integration-test failure'; END IF;
            RETURN NEW; END; $$;
            CREATE TRIGGER fail_apply_trigger BEFORE UPDATE ON order_journal FOR EACH ROW EXECUTE FUNCTION fail_apply();""")
        try:
            try:
                await b.ApplyExecution(con,cid,r)
            except asyncpg.PostgresError as exc:
                require('intentional integration-test failure' in str(exc),'Unexpected DB error')
            else:
                raise AssertionError('Expected real database rollback')
            s,j,t=await snapshot(con,cid)
            require(s['phase']==1 and s['shares']==0 and s['pending_action']==1 and j['status']=='PENDING' and not t,'Rollback did not restore all tables')
            require(b.phase[0]==1 and b.shares[0]==0 and b.pending_action[0]==1,'Memory changed on failed transaction')
        finally:
            await con.execute('DROP TRIGGER fail_apply_trigger ON order_journal; DROP FUNCTION fail_apply()')
    print('PASS 5: real transaction rollback, no premature memory mutation')
    # Simulate restart with a fresh bot object; mock only exchange reads.
    recovered=make_bot(module,pool)
    recovered.QueryOrder=AsyncMock(return_value={k:v for k,v in r.items() if k not in ('fills','transactTime')})
    recovered.QueryOrderTrades=AsyncMock(return_value=[dict(id=11,qty='2',quoteQty='100',commission='0.002',commissionAsset='SOL',isBuyer=True,time=1700000000000)])
    async with pool.acquire() as con:
        await recovered.RecoverPendingOrders(con)
        s,j,t=await snapshot(con,cid)
        require(s['phase']==2 and s['shares']==D('1.998') and j['status']=='APPLIED' and len(t)==1,'Recovery accounting')
    recovered.TradeRequest.assert_not_called()
    print('PASS 6: restart recovery from durable checkpoint without submitting any order')
    await seed(pool); b=make_bot(module,pool); cid=uuid4().hex
    await b.CreateOrderIntent(data(),'SOLUSDC',cid)
    async with pool.acquire() as con:
        await b.FinalizeNoExecution(con,cid,'Simulated expiry before submission')
        s,j,t=await snapshot(con,cid)
        require(s['pending_action']==0 and j['status']=='REJECTED' and not t,'Cancel failed')
    print('PASS 7: local cancellation leaves no outstanding order')
    await seed(pool); b=make_bot(module,pool); cid=uuid4().hex
    await b.CreateOrderIntent(data(),'SOLUSDC',cid)
    await b.MarkOrderForReconciliation(0,cid,'Simulated network timeout')
    async with pool.acquire() as con:
        s,j,t=await snapshot(con,cid)
        require(s['pending_action']==1 and s['reconciliation_required'] and j['status']=='RECONCILE' and not t,'Uncertain order not retained')
    require(b.execution_halted,'Bot failed to halt')
    print('PASS 8: unknown outcome persists pending action and reconciliation flag')
    b.TradeRequest.assert_not_called()


async def main():
    dsn=os.environ.get('BOT_TEST_DATABASE_URL')
    if not dsn:
        raise RuntimeError('Set BOT_TEST_DATABASE_URL to a disposable database named binancebot_test')
    module=load_bot()
    if dsn==os.environ.get('DATABASE_URL'):
        raise RuntimeError('Test and production connection strings must differ')
    admin=await asyncpg.connect(dsn, timeout=10)
    schema='v9test_'+uuid4().hex
    created=False; pool=None
    try:
        dbname=await admin.fetchval('SELECT current_database()')
        if dbname!='binancebot_test':
            raise RuntimeError('Refusing to modify any database other than binancebot_test')
        await admin.execute(f'CREATE SCHEMA "{schema}"'); created=True
        pool=await asyncpg.create_pool(dsn,min_size=1,max_size=2,server_settings={'search_path':schema},timeout=10)
        async with pool.acquire() as con:
            require(await con.fetchval('SELECT current_schema()')==schema,'Wrong schema')
            sql=SCHEMA_FILE.read_text(encoding='utf-8')
            await con.execute(sql); await con.execute(sql)
            await con.execute("""INSERT INTO regime(id,current_regime,raw_regime,pro_bullish_percent,pro_bearish_percent,average_above_ema,average_adx) VALUES(1,'stagnant_regime','stagnant_regime',0,0,0,0);
                INSERT INTO strategy_config(id,sd,gi,gd,min_mc,max_mc,starting_money,target_regime) VALUES(1,1,2,2,0,29,500,'stagnant_regime');""")
        print('PASS 0: schema migration runs twice in isolated test schema')
        with patch.object(module.requests,'get',side_effect=AssertionError('Binance GET forbidden')), patch.object(module.requests,'post',side_effect=AssertionError('Binance POST forbidden')):
            await run_cases(module,pool)
        print('ALL 9 POSTGRESQL INTEGRATION CHECKS PASSED')
    finally:
        if pool is not None:
            await pool.close()
        if created:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            print('Temporary test schema removed')
        await admin.close()


if __name__=='__main__':
    asyncio.run(main())
