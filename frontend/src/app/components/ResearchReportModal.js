'use client';

import React, { useState, useEffect } from 'react';
import { 
  FileText, 
  Printer, 
  X, 
  TrendingUp, 
  TrendingDown, 
  Brain, 
  ShieldAlert, 
  Activity, 
  CheckCircle2, 
  Clock,
  ExternalLink,
  Target,
  Scale,
  ShieldCheck,
  AlertTriangle
} from 'lucide-react';
import { API_BASE_URL } from '../config';

export default function ResearchReportModal({ isOpen, onClose, ticker }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!isOpen || !ticker) return;

    // Lock body scroll while modal is active
    document.body.style.overflow = 'hidden';

    let isMounted = true;
    setLoading(true);

    const isKnownETF = [
      'BEES', 'MON100', 'MONQ50', 'MAFANG', 'CPSEETF', 'GOLDETF', 'LIQUIDBEES', 'SILVERBEES',
      'ITBEES', 'SETFNN50', 'KOTAKNV20', 'MID150BEES', 'JUNIORBEES', 'HDFCNIFTY', 'ICICINIFTY', 'NIFTYETF',
      'SPY', 'QQQ', 'VOO', 'IVV', 'VTI', 'IWM', 'DIA', 'GLD', 'SLV'
    ].some(k => ticker.toUpperCase().includes(k));

    // Fetch live quote, fundamentals, valuation, risk metrics, technical analysis, ETF analysis (when ETF), and committee desk
    Promise.all([
      fetch(`${API_BASE_URL}/api/live?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE_URL}/api/valuation?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE_URL}/api/fundamentals?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE_URL}/api/portfolio-metrics?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE_URL}/api/analyze?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
      isKnownETF
        ? fetch(`${API_BASE_URL}/api/etf-analysis?ticker=${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null)
        : Promise.resolve(null),
      fetch(`${API_BASE_URL}/api/desk/evaluate/${encodeURIComponent(ticker)}`).then(r => r.ok ? r.json() : null).catch(() => null),
    ]).then(([quote, valuation, fundamentals, riskMetrics, analysis, etfAnalysis, desk]) => {
      if (!isMounted) return;
      const isUS = ticker && !ticker.endsWith('.NS') && !ticker.endsWith('.BO');
      const loc = isUS ? 'en-US' : 'en-IN';
      setData({
        quote,
        valuation,
        fundamentals,
        riskMetrics,
        analysis,
        etfAnalysis,
        desk,
        generatedAt: new Date().toLocaleString(loc, {
          dateStyle: 'medium',
          timeStyle: 'short'
        })
      });
      setLoading(false);
    });

    return () => { 
      isMounted = false;
      document.body.style.overflow = '';
    };
  }, [isOpen, ticker]);

  if (!isOpen) return null;

  const handlePrint = () => {
    window.print();
  };

  const isUS = ticker && !ticker.endsWith('.NS') && !ticker.endsWith('.BO');
  const q = data?.quote || {};
  const v = data?.valuation || {};
  const f = data?.fundamentals || {};
  const ratios = f.ratios || {};
  const rm = data?.riskMetrics?.risk_metrics || {};
  const mm = data?.riskMetrics?.market_metrics || {};
  const sum = data?.analysis?.summary || {};
  const etf = data?.etfAnalysis || null;
  const desk = data?.desk || null;
  const isETF = Boolean(etf?.ticker) || (
    ticker && [
      'BEES', 'MON100', 'MONQ50', 'MAFANG', 'CPSEETF', 'GOLDETF', 'LIQUIDBEES', 'SILVERBEES',
      'ITBEES', 'SETFNN50', 'KOTAKNV20', 'MID150BEES', 'JUNIORBEES', 'HDFCNIFTY', 'ICICINIFTY', 'NIFTYETF',
      'SPY', 'QQQ', 'VOO', 'IVV', 'VTI', 'IWM', 'DIA', 'GLD', 'SLV'
    ].some(k => ticker.toUpperCase().includes(k))
  );
  const currSym = q.currency_symbol || (isUS ? '$' : '₹');
  const loc = isUS ? 'en-US' : 'en-IN';

  return (
    <div 
      className="fixed inset-0 z-50 flex items-center justify-center p-2 sm:p-4 bg-black/80 backdrop-blur-md overflow-y-auto"
      onClick={onClose}
    >
      <div 
        className="w-full max-w-4xl bg-[#0e0e12] border border-white/10 rounded-2xl shadow-2xl overflow-hidden text-slate-200 my-2 sm:my-8 animate-in fade-in zoom-in-95 duration-200"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Top Bar (Hidden on print) */}
        <div className="flex items-center justify-between px-4 sm:px-6 py-3.5 sm:py-4 border-b border-white/[0.08] bg-white/[0.02] print:hidden gap-2 flex-wrap">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400 shrink-0">
              <FileText className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-white tracking-wide truncate">
                {isETF ? 'Executive ETF Intelligence Memo' : 'Executive Equity Research Memo'}
              </h2>
              <p className="text-[11px] text-slate-400 truncate">Institutional Snapshot · {ticker} {isETF ? '(Exchange Traded Fund)' : ''}</p>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0 ml-auto">
            <button
              onClick={handlePrint}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold shadow transition-all cursor-pointer"
            >
              <Printer className="w-3.5 h-3.5" /> <span className="hidden sm:inline">Print / Save PDF</span><span className="sm:hidden">Print</span>
            </button>
            <button
              onClick={onClose}
              className="p-1.5 text-slate-400 hover:text-white rounded-lg hover:bg-white/[0.06] transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Printable Report Body */}
        <div className="p-4 sm:p-8 bg-[#0a0a0d] print:bg-white print:text-black print:p-6" id="printable-research-report">
          {/* Print Header */}
          <div className="flex flex-col sm:flex-row sm:items-start justify-between border-b border-white/10 pb-4 sm:pb-6 mb-6 print:border-black gap-3">
            <div>
              <div className="flex items-center gap-3">
                <h1 className="text-2xl font-black tracking-tight text-white print:text-black">
                  {q.longName || q.shortName || ticker}
                </h1>
                <span className="px-2.5 py-0.5 rounded text-xs font-bold bg-blue-500/15 text-blue-400 border border-blue-500/30 print:border-black print:text-black">
                  {ticker}
                </span>
                {isETF && (
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-purple-500/15 text-purple-300 border border-purple-500/30 print:border-black print:text-black">
                    ETF
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-400 print:text-slate-600 mt-1">
                Exchange: {ticker.endsWith('.NS') ? 'National Stock Exchange (NSE)' : ticker.endsWith('.BO') ? 'Bombay Stock Exchange (BSE)' : 'Global'} · Currency: {q.currency || (isUS ? 'USD' : 'INR')}
              </p>
            </div>
            <div className="text-right">
              <span className="text-[10px] uppercase font-bold tracking-wider text-blue-400 print:text-black block">StockIQ Pro Intelligence</span>
              <p className="text-xs text-slate-400 print:text-slate-600 mt-0.5">{data?.generatedAt || 'Live'}</p>
            </div>
          </div>

          {loading ? (
            <div className="py-20 text-center text-slate-400">
              <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-3" />
              <p className="text-xs">Generating analytical research report…</p>
            </div>
          ) : (
            <div className="space-y-6">
              {/* Executive Summary Cards */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">Current Price</span>
                  <span className="text-xl font-bold text-white print:text-black">
                    {currSym}{q.price ? q.price.toLocaleString(loc) : '—'}
                  </span>
                  <span className={`text-xs block mt-1 font-semibold ${(q.change || 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                    {(q.change || 0) >= 0 ? '+' : ''}{q.change ? q.change.toFixed(2) : 0} ({q.changePct ? q.changePct.toFixed(2) : 0}%)
                  </span>
                </div>

                {isETF ? (
                  <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                    <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">3Y CAGR (vs Bench)</span>
                    <span className="text-xl font-bold text-white print:text-black">
                      {etf?.performance?.cagr_3y != null ? `${etf.performance.cagr_3y}%` : '—'}
                    </span>
                    <span className={`text-xs block mt-1 font-semibold ${
                      etf?.performance?.cagr_3y != null && etf?.performance?.bench_cagr_3y != null && etf.performance.cagr_3y >= etf.performance.bench_cagr_3y
                        ? 'text-emerald-400' : 'text-slate-400'
                    }`}>
                      {etf?.performance?.cagr_3y != null && etf?.performance?.bench_cagr_3y != null
                        ? `${(etf.performance.cagr_3y - etf.performance.bench_cagr_3y) >= 0 ? '+' : ''}${(etf.performance.cagr_3y - etf.performance.bench_cagr_3y).toFixed(1)}% vs Bench`
                        : 'Benchmark replication'}
                    </span>
                  </div>
                ) : (
                  <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                    <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">DCF Fair Value</span>
                    <span className="text-xl font-bold text-white print:text-black">
                      {v.fair_value != null ? `${currSym}${v.fair_value.toLocaleString(loc)}` : '—'}
                    </span>
                    <span className={`text-xs block mt-1 font-semibold ${(v.upside_downside || 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                      {v.upside_downside != null ? `${v.upside_downside >= 0 ? '+' : ''}${v.upside_downside.toFixed(1)}% Fair Value Gap` : (v.valuation_status || 'Unavailable')}
                    </span>
                  </div>
                )}

                <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">52W Range</span>
                  <span className="text-xs font-bold text-white print:text-black block mt-1">
                    {currSym}{q.fiftyTwoWeekLow ? q.fiftyTwoWeekLow.toLocaleString(loc) : '—'} - {currSym}{q.fiftyTwoWeekHigh ? q.fiftyTwoWeekHigh.toLocaleString(loc) : '—'}
                  </span>
                  <span className="text-[10px] text-slate-400 block mt-1">Annual Volatility Corridor</span>
                </div>

                {isETF ? (
                  <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                    <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">SIP Suitability</span>
                    <span className="text-sm font-bold block mt-1 text-emerald-400">
                      {etf?.sip_score != null ? `${etf.sip_score}/10` : '—'}
                    </span>
                    <span className="text-[10px] text-slate-400 block mt-1">
                      {etf?.sip_label || 'Systematic Accumulation'}
                    </span>
                  </div>
                ) : (
                  <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/[0.06] print:border-slate-300">
                    <span className="text-[10px] text-slate-400 uppercase font-semibold block mb-1">Valuation Status</span>
                    <span className={`text-sm font-bold block mt-1 ${
                      (v.upside_downside || 0) > 10 ? 'text-emerald-400' : (v.upside_downside || 0) < -10 ? 'text-amber-400' : 'text-blue-400'
                    }`}>
                      {(v.upside_downside || 0) > 15 ? 'UNDERVALUED' : (v.upside_downside || 0) < -15 ? 'PREMIUM PRICED' : 'FAIR VALUE'}
                    </span>
                    <span className="text-[10px] text-slate-400 block mt-1">Discounted Cash Flow</span>
                  </div>
                )}
              </div>

              {/* Three-Column Analytical Deep Dive */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {/* Financial Health / ETF Structure */}
                {isETF ? (
                  <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black mb-3 flex items-center gap-1.5">
                      <Activity className="w-3.5 h-3.5 text-blue-400" /> ETF Structure &amp; Health
                    </h3>
                    <div className="space-y-2.5 text-xs">
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">AUM (Fund Size)</span>
                        <span className="font-bold text-white print:text-black">{etf?.etf_meta?.aum_display || '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Expense Ratio</span>
                        <span className="font-bold text-white print:text-black">{etf?.etf_meta?.expense_ratio_pct != null ? `${etf.etf_meta.expense_ratio_pct}%` : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Tracking Error</span>
                        <span className="font-bold text-emerald-400 print:text-black">{etf?.performance?.tracking_error_annual != null ? `${etf.performance.tracking_error_annual}%` : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Benchmark</span>
                        <span className="font-bold text-white print:text-black">{etf?.etf_meta?.benchmark_ticker || '—'}</span>
                      </div>
                      <div className="flex justify-between py-1">
                        <span className="text-slate-400 print:text-slate-600">Health Checklist</span>
                        <span className="font-bold text-white print:text-black">{etf?.health_score_label || '—'}</span>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black mb-3 flex items-center gap-1.5">
                      <Activity className="w-3.5 h-3.5 text-blue-400" /> Fundamental Health
                    </h3>
                    <div className="space-y-2.5 text-xs">
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Trailing P/E</span>
                        <span className="font-bold text-white print:text-black">{(ratios.pe_ratio ?? f.trailingPE) != null ? Number(ratios.pe_ratio ?? f.trailingPE).toFixed(2) : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Price to Book</span>
                        <span className="font-bold text-white print:text-black">{(ratios.pb_ratio ?? f.priceToBook) != null ? Number(ratios.pb_ratio ?? f.priceToBook).toFixed(2) : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Return on Equity</span>
                        <span className="font-bold text-white print:text-black">{(ratios.roe ?? f.returnOnEquity) != null ? `${(Number(ratios.roe ?? f.returnOnEquity) * 100).toFixed(2)}%` : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                        <span className="text-slate-400 print:text-slate-600">Profit Margin</span>
                        <span className="font-bold text-white print:text-black">{(ratios.profit_margins ?? f.profitMargins) != null ? `${(Number(ratios.profit_margins ?? f.profitMargins) * 100).toFixed(2)}%` : '—'}</span>
                      </div>
                      <div className="flex justify-between py-1">
                        <span className="text-slate-400 print:text-slate-600">Debt to Equity</span>
                        <span className="font-bold text-white print:text-black">{(ratios.debt_to_equity ?? f.debtToEquity) != null ? (Number(ratios.debt_to_equity ?? f.debtToEquity) / 100).toFixed(2) : '—'}</span>
                      </div>
                    </div>
                  </div>
                )}

                {/* Technical Momentum & Trend */}
                <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black mb-3 flex items-center gap-1.5">
                    <TrendingUp className="w-3.5 h-3.5 text-emerald-400" /> Technical &amp; Trend
                  </h3>
                  <div className="space-y-2.5 text-xs">
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Core Signal</span>
                      <span className={`font-bold ${sum.signal === 'BUY' ? 'text-emerald-400' : sum.signal === 'SELL' ? 'text-rose-400' : 'text-amber-400'} print:text-black`}>
                        {sum.signal || 'HOLD'}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">50 Day MA</span>
                      <span className="font-bold text-white print:text-black">{sum.ma50 ? `${currSym}${sum.ma50.toLocaleString(loc)}` : '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">200 Day MA</span>
                      <span className="font-bold text-amber-300 print:text-black">{sum.ma200 ? `${currSym}${sum.ma200.toLocaleString(loc)}` : '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Cross Status</span>
                      <span className={`font-bold ${sum.ma50 && sum.ma200 && sum.ma50 > sum.ma200 ? 'text-emerald-400' : 'text-rose-400'} print:text-black`}>
                        {sum.ma50 && sum.ma200 ? (sum.ma50 > sum.ma200 ? 'Golden Cross' : 'Death Cross') : 'Neutral'}
                      </span>
                    </div>
                    <div className="flex justify-between py-1">
                      <span className="text-slate-400 print:text-slate-600">RSI (14)</span>
                      <span className="font-bold text-white print:text-black">{sum.rsi ? sum.rsi.toFixed(1) : '—'}</span>
                    </div>
                  </div>
                </div>

                {/* Institutional Risk & Volatility */}
                <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black mb-3 flex items-center gap-1.5">
                    <ShieldAlert className="w-3.5 h-3.5 text-purple-400" /> Institutional Risk
                  </h3>
                  <div className="space-y-2.5 text-xs">
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Sharpe Ratio</span>
                      <span className="font-bold text-white print:text-black">{rm.sharpe_ratio ?? '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Sortino Ratio</span>
                      <span className="font-bold text-emerald-400 print:text-black">{rm.sortino_ratio ?? '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Calmar Ratio</span>
                      <span className="font-bold text-emerald-400 print:text-black">{rm.calmar_ratio ?? '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Max Drawdown</span>
                      <span className="font-bold text-rose-400 print:text-black">{rm.max_drawdown ? `${rm.max_drawdown}%` : '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Beta vs Bench</span>
                      <span className="font-bold text-white print:text-black">{mm.beta ?? '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">Annual Vol</span>
                      <span className="font-bold text-white print:text-black">{rm.annual_volatility ? `${rm.annual_volatility}%` : '—'}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-white/[0.04] print:border-slate-200">
                      <span className="text-slate-400 print:text-slate-600">VaR 95% (1D)</span>
                      <span className="font-bold text-rose-400 print:text-black">{rm.var_95_daily ? `${rm.var_95_daily}%` : '—'}</span>
                    </div>
                    <div className="flex justify-between py-1">
                      <span className="text-slate-400 print:text-slate-600">CVaR 95% (ES)</span>
                      <span className="font-bold text-rose-400 print:text-black">{rm.expected_shortfall_95 ? `${rm.expected_shortfall_95}%` : '—'}</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Multi-Desk Institutional Committee & CRO Risk Gate */}
              {desk && (
                <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                  <div className="flex items-center justify-between mb-3 border-b border-white/[0.04] pb-2 print:border-slate-200 flex-wrap gap-2">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black flex items-center gap-1.5">
                      <Scale className="w-3.5 h-3.5 text-indigo-400" /> Institutional Committee &amp; CRO Gate
                    </h3>
                    <div className="flex items-center gap-2">
                      <span className={`text-[10px] font-black uppercase px-2 py-0.5 rounded-full border ${
                        desk.committee_state === 'BULLISH' ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' :
                        desk.committee_state === 'BEARISH' ? 'bg-rose-500/15 text-rose-300 border-rose-500/30' :
                        'bg-amber-500/15 text-amber-300 border-amber-500/30'
                      } print:text-black print:border-black`}>
                        {desk.committee_state} ({desk.committee_score}/100)
                      </span>
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-white/[0.04] text-slate-300 border border-white/[0.08] print:text-black print:border-black">
                        {desk.action_state}
                      </span>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs mb-3">
                    {/* Red-Teaming Duel Highlights */}
                    <div className="p-3 rounded-lg bg-emerald-500/5 border border-emerald-500/15 print:border-slate-200">
                      <span className="text-[10px] font-bold text-emerald-400 uppercase tracking-wider block mb-1">
                        Bullish Catalysts (Long Thesis)
                      </span>
                      <div className="space-y-1 text-[11px] text-slate-300 print:text-slate-800">
                        {desk.desks?.fundamental?.evidence?.filter(e => e.status?.includes('BULL') || e.status === 'OK').slice(0, 1).map((e, idx) => (
                          <p key={idx}>• <strong>{e.factor}:</strong> {e.detail}</p>
                        ))}
                        {desk.desks?.technical?.evidence?.filter(e => e.status?.includes('BULL')).slice(0, 1).map((e, idx) => (
                          <p key={idx}>• <strong>{e.factor}:</strong> {e.detail}</p>
                        ))}
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-rose-500/5 border border-rose-500/15 print:border-slate-200">
                      <span className="text-[10px] font-bold text-rose-400 uppercase tracking-wider block mb-1">
                        Skeptic Adversary (Bear Red-Team)
                      </span>
                      <div className="space-y-1 text-[11px] text-slate-300 print:text-slate-800">
                        {(() => {
                          const riskList = (desk.risk_gate?.risk_factors || []).filter(rf => rf.severity !== 'OK' && rf.severity !== 'NORMAL').slice(0, 2);
                          return riskList.length > 0 ? (
                            riskList.map((rf, idx) => (
                              <p key={idx}>• <strong>{rf.factor}:</strong> {rf.severity} ({String(rf.value)})</p>
                            ))
                          ) : (
                            <p className="italic text-slate-500">No critical risk flags active.</p>
                          );
                        })()}
                      </div>
                    </div>
                  </div>

                  {/* Thesis Invalidation Triggers (Evidence-Driven) */}
                  {desk.thesis_invalidation_triggers && desk.thesis_invalidation_triggers.length > 0 && (
                    <div className="p-3 rounded-lg bg-amber-500/5 border border-amber-500/20 mb-3 print:border-slate-200">
                      <span className="text-[10px] font-bold text-amber-400 uppercase tracking-wider block mb-1.5 flex items-center gap-1.5">
                        <AlertTriangle className="w-3 h-3 text-amber-400" />
                        Thesis Invalidation Triggers (Evidence-Driven)
                      </span>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px]">
                        {desk.thesis_invalidation_triggers.map((trigger, idx) => (
                          <div key={idx} className="flex items-start gap-1.5 bg-black/20 p-1.5 rounded border border-white/[0.04] print:border-slate-200">
                            <span className="text-amber-400 font-bold">•</span>
                            <span className="text-slate-300 print:text-black">
                              {trigger.condition}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* CRO Gate & Trade Geometry Row */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-white/[0.04] print:border-slate-200 text-center">
                    <div className="p-2 rounded-lg bg-white/[0.02] border border-white/[0.04] print:border-slate-200">
                      <span className="text-[9px] text-slate-400 uppercase block mb-0.5">CRO Gate</span>
                      <span className="text-xs font-bold text-white print:text-black">{desk.risk_gate?.state || 'PASS'}</span>
                    </div>
                    <div className="p-2 rounded-lg bg-white/[0.02] border border-white/[0.04] print:border-slate-200">
                      <span className="text-[9px] text-slate-400 uppercase block mb-0.5">Sizing Cap</span>
                      <span className="text-xs font-bold text-indigo-300 print:text-black">{((desk.risk_gate?.sizing_cap_pct ?? 1) * 100).toFixed(0)}%</span>
                    </div>
                    <div className="p-2 rounded-lg bg-white/[0.02] border border-white/[0.04] print:border-slate-200">
                      <span className="text-[9px] text-slate-400 uppercase block mb-0.5">Stop Loss (ATR)</span>
                      <span className="text-xs font-bold text-rose-400 font-mono print:text-black">
                        {desk.trade_geometry?.stop_loss ? `${currSym}${desk.trade_geometry.stop_loss.toLocaleString(loc)}` : 'N/A'}
                      </span>
                    </div>
                    <div className="p-2 rounded-lg bg-white/[0.02] border border-white/[0.04] print:border-slate-200">
                      <span className="text-[9px] text-slate-400 uppercase block mb-0.5">Target 1 (2R)</span>
                      <span className="text-xs font-bold text-emerald-400 font-mono print:text-black">
                        {desk.trade_geometry?.target1 ? `${currSym}${desk.trade_geometry.target1.toLocaleString(loc)}` : 'N/A'}
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* Analytical Synthesis & Model View */}
              <div className="p-4 rounded-xl bg-white/[0.02] border border-white/[0.06] print:border-slate-300">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 print:text-black mb-3 flex items-center gap-1.5">
                  <Brain className="w-3.5 h-3.5 text-purple-400" /> Quantitative Intelligence Summary
                </h3>
                <div className="space-y-2 text-xs leading-relaxed text-slate-300 print:text-slate-700">
                  {isETF ? (
                    <>
                      <p>
                        <strong>ETF Replication &amp; Alpha:</strong> Replicating benchmark {etf?.etf_meta?.benchmark_ticker ? `(${etf.etf_meta.benchmark_ticker})` : ''} with {etf?.performance?.tracking_error_annual != null ? `${etf.performance.tracking_error_annual}% annualised tracking error` : 'tight tracking'}. 3-Year CAGR stands at {etf?.performance?.cagr_3y != null ? `${etf.performance.cagr_3y}%` : '—'}.
                      </p>
                      <p>
                        <strong>Systematic Accumulation (SIP):</strong> Rated {etf?.sip_score ?? '—'}/10 ({etf?.sip_label || 'Accumulation Candidate'}) based on institutional fund liquidity, cost ratio compounding, and low return dispersion across multi-year cycles.
                      </p>
                    </>
                  ) : (
                    <>
                      <p>
                        <strong>Valuation Horizon:</strong> The DCF model projects intrinsic worth based on free cash flows discounted at a normalized Cost of Equity. The gap indicates potential medium-to-long term margin of safety.
                      </p>
                      <p>
                        <strong>Volatility Profiling:</strong> Operating within a 52-week corridor of {currSym}{q.fiftyTwoWeekLow?.toFixed(0) || '—'} to {currSym}{q.fiftyTwoWeekHigh?.toFixed(0) || '—'}. Positioned at {
                          q.price && q.fiftyTwoWeekHigh
                            ? `${(((q.fiftyTwoWeekHigh - q.price) / q.fiftyTwoWeekHigh) * 100).toFixed(1)}% below annual peak.`
                            : 'balanced distribution.'
                        }
                      </p>
                    </>
                  )}
                </div>
              </div>

              {/* Disclaimer */}
              <div className="p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04] text-[10px] text-slate-500 print:text-slate-600 leading-normal">
                <p>
                  <strong>Disclaimer:</strong> This automated institutional equity research report is compiled for informational and quantitative analytical purposes by StockIQ Pro. It does not constitute financial advice, solicitation, or a recommendation to buy or sell securities. Past returns and machine learning forecasts do not guarantee future outcomes.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
