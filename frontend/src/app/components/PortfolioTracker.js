'use client';

import React, { useState, useCallback, useEffect, useRef, useMemo } from 'react';
import {
  PieChart, Pie, Cell, Tooltip as RTooltip, ResponsiveContainer,
  LineChart, Line, XAxis, YAxis, CartesianGrid, Legend,
  ScatterChart, Scatter, ZAxis,
} from 'recharts';
import {
  Plus, Trash2, RefreshCw, TrendingUp, TrendingDown,
  AlertCircle, Briefcase, ShieldAlert, Search, X,
  Lightbulb, Zap, Target, ArrowDownRight, Sparkles, Wallet,
  Upload, Flame, Sliders, Layers, Lock, ShieldCheck, Activity, FolderPlus, Edit2, Scale,
} from 'lucide-react';
import SmartCapitalAdvisor from './SmartCapitalAdvisor';
import PortfolioLossRecoveryDesk from './PortfolioLossRecoveryDesk';
import PortfolioProfitDesk from './PortfolioProfitDesk';
import PortfolioStressLab from './PortfolioStressLab';
import PortfolioXRayAnalytics from './PortfolioXRayAnalytics';
import PortfolioMonteCarloWealth from './PortfolioMonteCarloWealth';
import PortfolioTaxDesk from './PortfolioTaxDesk';
import Header from './Header';
import InfoBadge from './InfoBadge';
import { API_BASE_URL } from '../config';

const MULTI_PORTFOLIO_KEY = 'stockiq_multi_portfolios_v2';
const LEGACY_PORTFOLIO_KEY = 'stockiq_portfolio_v1';

const DEFAULT_PORTFOLIOS = [
  { id: 'main', name: 'Main Wealth', rows: [] },
  { id: 'growth', name: 'Alpha Growth', rows: [] },
  { id: 'dividend', name: 'Dividend Income', rows: [] },
];

const CHART_COLORS = [
  '#6366f1', '#10b981', '#f59e0b', '#ef4444', '#06b6d4',
  '#8b5cf6', '#f97316', '#84cc16', '#ec4899', '#14b8a6',
];

// ── helpers ──────────────────────────────────────────────────────────────────
const fmt    = (n, d = 2) => n == null ? 'N/A' : Number(n).toFixed(d);
const fmtINR = (n) => n == null ? 'N/A' : `₹${Number(n).toLocaleString('en-IN', { maximumFractionDigits: 0 })}`;
const pSign  = (v) => v >= 0 ? '+' : '';
const pColor = (v) => v > 0 ? 'text-emerald-400' : v < 0 ? 'text-rose-400' : 'text-slate-400';
const pBg    = (v) => v > 0 ? 'bg-emerald-500/10 border-emerald-500/20' : v < 0 ? 'bg-rose-500/10 border-rose-500/20' : 'bg-white/[0.03] border-white/[0.06]';

const fmtPriceDate = (dtStr) => {
  if (!dtStr) return '';
  try {
    const parts = dtStr.split(' ');
    const dateParts = parts[0].split('-');
    const timeParts = parts[1].split(':');
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const day = parseInt(dateParts[2]);
    const month = months[parseInt(dateParts[1]) - 1];
    const hourMin = `${timeParts[0]}:${timeParts[1]}`;
    const tz = parts[2] || '';
    return `${day} ${month} ${hourMin} ${tz}`.trim();
  } catch {
    return dtStr;
  }
};

// ── Ticker autocomplete search ────────────────────────────────────────────────
function TickerSearch({ value, onChange }) {
  const [query, setQuery]   = useState(value || '');
  const [results, setResults] = useState([]);
  const [open, setOpen]     = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    const handler = (e) => { if (!ref.current?.contains(e.target)) setOpen(false); };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  useEffect(() => {
    if (query.trim().length < 1) { setResults([]); return; }
    const t = setTimeout(async () => {
      try {
        const r = await fetch(`${API_BASE_URL}/api/tickers?q=${encodeURIComponent(query.trim())}&limit=8`);
        if (r.ok) {
          const j = await r.json();
          setResults(j.tickers || []);
          setOpen(true);
        }
      } catch { setResults([]); }
    }, 150);
    return () => clearTimeout(t);
  }, [query]);

  const pick = (t) => {
    setQuery(t.symbol);
    onChange(t.symbol);
    setResults([]);
    setOpen(false);
  };

  return (
    <div ref={ref} className="relative w-full">
      <div className="flex items-center gap-2 px-2.5 py-1.5 bg-white/[0.04] border border-white/[0.08] rounded-lg focus-within:border-indigo-500/50 transition">
        <Search className="h-3.5 w-3.5 text-slate-500 shrink-0" />
        <input
          value={query}
          onChange={e => { setQuery(e.target.value); onChange(e.target.value); }}
          onFocus={() => { if (results.length > 0) setOpen(true); }}
          onBlur={() => {
            // If results are open and user didn't pick, pick the #1 match
            if (results.length > 0 && results[0]?.symbol) {
              pick(results[0]);
              return;
            }
            if (query && !query.includes('.') && !query.startsWith('^')) {
              const sym = query.toUpperCase() + '.NS';
              setQuery(sym);
              onChange(sym);
            }
          }}
          placeholder="Smart search (e.g. SBI, Tata Motors, 500325)…"
          className="bg-transparent text-xs text-white placeholder-slate-600 outline-none flex-1 min-w-0"
        />
        {query && (
          <button onClick={() => { setQuery(''); onChange(''); setResults([]); }} className="shrink-0">
            <X className="h-3 w-3 text-slate-600 hover:text-slate-300" />
          </button>
        )}
      </div>
      {open && results.length > 0 && (
        <div className="absolute z-[999] top-full mt-1 left-0 w-72 bg-[#111] border border-white/[0.12] rounded-xl shadow-2xl" style={{boxShadow:'0 20px 60px rgba(0,0,0,0.8)'}}>
          {results.map((t, i) => (
            <button
              key={t.symbol}
              onMouseDown={e => { e.preventDefault(); pick(t); }}
              className={`w-full flex items-center gap-3 px-3 py-2.5 hover:bg-white/[0.07] text-left transition ${i < results.length-1 ? 'border-b border-white/[0.05]' : ''}`}
            >
              <div className="h-7 w-7 rounded-lg bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center shrink-0">
                <span className="text-[8px] font-black text-indigo-400">{t.symbol.replace('.NS','').replace('.BO','').slice(0,3)}</span>
              </div>
              <div className="min-w-0">
                <p className="text-[11px] font-bold text-white">{t.symbol.replace('.NS','').replace('.BO','')}</p>
                <p className="text-[9px] text-slate-500 truncate">{t.name}</p>
              </div>
              {t.sector && <span className="ml-auto text-[9px] text-indigo-400 shrink-0 bg-indigo-500/10 px-1.5 py-0.5 rounded">{t.sector}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Allocation pie ────────────────────────────────────────────────────────────
function AllocationPie({ holdings }) {
  const data = holdings.map((h, i) => ({
    name: h.ticker.replace('.NS','').replace('.BO',''),
    value: h.curr_value,
    color: CHART_COLORS[i % CHART_COLORS.length],
  }));

  return (
    <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4">
      <div className="flex items-center justify-between mb-3">
        <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider">Asset Allocation</p>
        <InfoBadge
          title="Portfolio Asset Allocation"
          what="Rupee and percentage distribution of your capital across individual stocks, ETFs, and asset classes."
          why="Determines over 90% of long-term investment return variance according to empirical financial studies."
          interpretation="Avoid single-stock concentrations >20% to prevent idiosyncratic stock failure risk."
        />
      </div>
      <ResponsiveContainer width="100%" height={180}>
        <PieChart>
          <Pie data={data} cx="50%" cy="50%" innerRadius={50} outerRadius={80}
            paddingAngle={2} dataKey="value">
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.color} />
            ))}
          </Pie>
          <RTooltip
            formatter={(v, n) => [fmtINR(v), n]}
            contentStyle={{ background: '#0d0d0d', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '8px', fontSize: '11px' }}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="space-y-1 mt-1">
        {data.map((d, i) => (
          <div key={i} className="flex items-center gap-2 text-[10px]">
            <span className="h-2 w-2 rounded-full shrink-0" style={{ background: d.color }} />
            <span className="text-slate-100 flex-1">{d.name}</span>
            <span className="text-slate-200 font-bold">{holdings[i]?.weight_pct}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Sector Allocation pie ────────────────────────────────────────────────────
function SectorAllocation({ holdings }) {
  // Aggregate current values by sector
  const sectors = {};
  holdings.forEach(h => {
    const s = h.sector || 'Other';
    sectors[s] = (sectors[s] || 0) + h.curr_value;
  });

  const totalVal = Object.values(sectors).reduce((a, b) => a + b, 0);

  const data = Object.keys(sectors).map((s, i) => ({
    name: s,
    value: sectors[s],
    pct: totalVal > 0 ? ((sectors[s] / totalVal) * 100).toFixed(1) : '0.0',
    color: CHART_COLORS[(i + 4) % CHART_COLORS.length],
  })).sort((a, b) => b.value - a.value);

  return (
    <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4">
      <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider mb-3">Sector Distribution</p>
      <ResponsiveContainer width="100%" height={180}>
        <PieChart>
          <Pie data={data} cx="50%" cy="50%" innerRadius={50} outerRadius={80}
            paddingAngle={2} dataKey="value">
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.color} />
            ))}
          </Pie>
          <RTooltip
            formatter={(v, n) => [fmtINR(v), n]}
            contentStyle={{ background: '#0d0d0d', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '8px', fontSize: '11px' }}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="space-y-1 mt-1">
        {data.map((d, i) => (
          <div key={i} className="flex items-center gap-2 text-[10px]">
            <span className="h-2 w-2 rounded-full shrink-0" style={{ background: d.color }} />
            <span className="text-slate-100 flex-1">{d.name}</span>
            <span className="text-slate-200 font-bold">{d.pct}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Correlation heatmap ───────────────────────────────────────────────────────
function CorrelationHeatmap({ pairs, tickers }) {
  if (!pairs?.length || tickers.length < 2) return null;
  const unique = [...new Set(pairs.map(p => p.a))];

  const corrOf = (a, b) => pairs.find(p => p.a === a && p.b === b)?.corr ?? 0;
  const cellColor = (v) => {
    if (v >= 0.7)  return 'rgba(239,68,68,0.5)';
    if (v >= 0.4)  return 'rgba(245,158,11,0.4)';
    if (v >= 0)    return 'rgba(99,102,241,0.3)';
    return 'rgba(16,185,129,0.3)';
  };
  const short = (t) => t.replace('.NS','').replace('.BO','');

  return (
    <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4 overflow-x-auto">
      <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider mb-3">Correlation Matrix (1Y Returns)</p>
      <table className="text-[9px] border-collapse">
        <thead>
          <tr>
            <th className="w-16" />
            {unique.map(t => (
              <th key={t} className="px-2 py-1 text-slate-300 font-bold text-center w-14">{short(t)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {unique.map(a => (
            <tr key={a}>
              <td className="pr-2 text-slate-300 font-bold text-right">{short(a)}</td>
              {unique.map(b => {
                const v = corrOf(a, b);
                return (
                  <td key={b} className="px-1 py-1 text-center font-bold rounded"
                    style={{ background: cellColor(v), color: '#fff', minWidth: '48px' }}>
                    {fmt(v, 2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="flex items-center gap-4 mt-3 text-[9px] text-slate-500">
        <span className="flex items-center gap-1"><span className="h-2 w-3 rounded" style={{background:'rgba(239,68,68,0.5)'}} /> High (≥0.7)</span>
        <span className="flex items-center gap-1"><span className="h-2 w-3 rounded" style={{background:'rgba(245,158,11,0.4)'}} /> Medium</span>
        <span className="flex items-center gap-1"><span className="h-2 w-3 rounded" style={{background:'rgba(99,102,241,0.3)'}} /> Low</span>
        <span className="flex items-center gap-1"><span className="h-2 w-3 rounded" style={{background:'rgba(16,185,129,0.3)'}} /> Negative</span>
      </div>
    </div>
  );
}

// ── Price history chart ───────────────────────────────────────────────────────
function PriceHistoryChart({ history, holdings }) {
  const [showAllStocks, setShowAllStocks] = useState(false);

  // Filter out NIFTY50 from holding tickers list
  const tickers = Object.keys(history).filter(t => t !== 'NIFTY50');
  if (!tickers.length) return null;

  // Merge all dates, normalize to % return from start
  const dateSet = new Set();
  Object.keys(history).forEach(t => history[t].forEach(p => dateSet.add(p.date)));
  const dates = [...dateSet].sort();

  const priceAt = (t, date) => {
    const arr = history[t];
    const entry = arr.find(p => p.date === date);
    return entry?.price ?? null;
  };

  // First valid price per ticker (for normalization)
  const base = {};
  Object.keys(history).forEach(t => {
    base[t] = history[t][0]?.price || 1;
  });

  const getWeight = (t) => {
    const found = holdings.find(h => h.ticker === t);
    return (found?.weight_pct || 0) / 100;
  };

  const chartData = dates.map(d => {
    const row = { date: d.slice(2, 7) };
    
    // Individual stocks
    tickers.forEach(t => {
      const p = priceAt(t, d);
      row[t.replace('.NS','').replace('.BO','')] = p ? +((p / base[t] - 1) * 100).toFixed(2) : undefined;
    });

    // Nifty 50 benchmark
    if (history['NIFTY50']) {
      const nfty = priceAt('NIFTY50', d);
      row['Nifty 50'] = nfty ? +((nfty / base['NIFTY50'] - 1) * 100).toFixed(2) : undefined;
    }

    // Weighted Portfolio Return
    let portRet = 0;
    let totalW = 0;
    tickers.forEach(t => {
      const p = priceAt(t, d);
      const w = getWeight(t);
      if (p && base[t]) {
        portRet += (p / base[t] - 1) * w;
        totalW += w;
      }
    });
    if (totalW > 0) {
      row['Portfolio'] = +((portRet / totalW) * 100).toFixed(2);
    }

    return row;
  });

  return (
    <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider">Portfolio Performance vs Nifty 50</p>
          <p className="text-[9px] text-slate-550">1-Year normalized return curve</p>
        </div>
        <label className="flex items-center gap-1.5 text-[10px] text-slate-350 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={showAllStocks}
            onChange={e => setShowAllStocks(e.target.checked)}
            className="rounded border-white/[0.1] bg-white/[0.04] text-indigo-500 focus:ring-0 focus:ring-offset-0 h-3 w-3"
          />
          Show individual assets
        </label>
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={chartData} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
          <CartesianGrid strokeDasharray="2 4" stroke="rgba(255,255,255,0.04)" />
          <XAxis dataKey="date" tick={{ fontSize: 9, fill: '#555' }} tickLine={false} axisLine={false} interval="preserveStartEnd" />
          <YAxis tick={{ fontSize: 9, fill: '#555' }} tickLine={false} axisLine={false} tickFormatter={v => `${v}%`} />
          <RTooltip
            formatter={(v, n) => [`${v}%`, n]}
            contentStyle={{ background: '#0d0d0d', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '8px', fontSize: '10px' }}
          />
          <Legend wrapperStyle={{ fontSize: '9px', paddingTop: '8px' }} iconType="circle" iconSize={6} />
          
          {/* Bold Portfolio Line */}
          <Line type="monotone" dataKey="Portfolio" stroke="#818cf8" strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} connectNulls name="Portfolio (Weighted)" />
          
          {/* Dashed Nifty 50 Benchmark Line */}
          {history['NIFTY50'] && (
            <Line type="monotone" dataKey="Nifty 50" stroke="#64748b" strokeWidth={1.5} strokeDasharray="4 4" dot={false} activeDot={false} connectNulls name="Nifty 50 (Benchmark)" />
          )}

          {/* Individual Stock Lines */}
          {showAllStocks && tickers.map((t, i) => (
            <Line key={t} type="monotone" dataKey={t.replace('.NS','').replace('.BO','')}
              stroke={CHART_COLORS[i % CHART_COLORS.length]} strokeWidth={1} dot={false} opacity={0.55} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// Custom scatter tooltip for Markowitz Frontier
const CustomScatterTooltip = ({ active, payload }) => {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="bg-[#09090b]/95 border border-white/[0.08] p-3 rounded-xl shadow-2xl backdrop-blur-md text-[10px]">
        <p className="font-bold text-slate-450 uppercase tracking-wider mb-1">Simulated Portfolio</p>
        <div className="space-y-0.5 font-mono text-white">
          <p>Ann. Return: <span className="font-bold text-indigo-400">{data.return_pct}%</span></p>
          <p>Ann. Volatility: <span className="font-bold text-slate-300">{data.volatility_pct}%</span></p>
          <p>Sharpe Ratio: <span className="font-bold text-emerald-405">{data.sharpe}</span></p>
        </div>
      </div>
    );
  }
  return null;
};

// ── Portfolio Optimizer (Markowitz Frontier) ──────────────────────────────────
function PortfolioOptimizer({ optResult, loading, error, onRebalance }) {
  const [activeTab, setActiveTab] = useState('max_sharpe'); // 'max_sharpe' or 'min_vol'

  if (loading) {
    return (
      <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-6 text-center">
        <RefreshCw className="h-6 w-6 text-indigo-400 animate-spin mx-auto mb-2" />
        <p className="text-xs text-slate-300 font-medium animate-pulse">Running Markowitz Portfolio Optimization &amp; Monte Carlo Simulations...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl bg-rose-500/10 border border-rose-500/20 p-4 text-rose-400 text-xs flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span>Optimization Error: {error}</span>
      </div>
    );
  }

  if (!optResult) {
    return (
      <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-6 text-center text-slate-500 text-xs">
        Add at least 2 valid stocks and click &quot;Analyse Portfolio&quot; to run Markowitz Efficient Frontier optimization.
      </div>
    );
  }

  const selected = activeTab === 'max_sharpe' ? optResult.max_sharpe : optResult.min_volatility;
  const current = optResult.current;

  return (
    <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4 sm:p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.05] pb-3">
        <div>
          <div className="flex items-center gap-2">
            <p className="text-xs sm:text-sm font-bold text-white flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-indigo-400 animate-pulse" />
              Markowitz Efficient Frontier &amp; Optimizer
            </p>
            <InfoBadge infoKey="mpt_efficient_frontier" />
          </div>
          <p className="text-[9px] text-slate-400">Institutional-grade Modern Portfolio Theory (MPT) weight reallocation</p>
        </div>
        
        {/* Tab Selector */}
        <div className="flex bg-[#0a0a0f] border border-white/[0.08] p-0.5 rounded-lg text-[10px] font-bold">
          <button
            onClick={() => setActiveTab('max_sharpe')}
            className={`px-3 py-1.5 rounded-md transition cursor-pointer ${activeTab === 'max_sharpe' ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white'}`}
          >
            Max Sharpe Ratio
          </button>
          <button
            onClick={() => setActiveTab('min_vol')}
            className={`px-3 py-1.5 rounded-md transition cursor-pointer ${activeTab === 'min_vol' ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white'}`}
          >
            Min Volatility
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        
        {/* SCATTER CHART */}
        <div className="space-y-2">
          <p className="text-[10px] text-slate-300 uppercase tracking-wider font-bold">Efficient Frontier Scatter (1Y Returns)</p>
          <div className="h-[200px] w-full bg-white/[0.01] border border-white/[0.03] rounded-xl overflow-hidden p-2 relative">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 10, bottom: -10, left: -25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                <XAxis type="number" dataKey="volatility_pct" name="Volatility" unit="%" tick={{ fontSize: 8, fill: '#555' }} domain={['auto', 'auto']} tickLine={false} axisLine={false} />
                <YAxis type="number" dataKey="return_pct" name="Return" unit="%" tick={{ fontSize: 8, fill: '#555' }} domain={['auto', 'auto']} tickLine={false} axisLine={false} />
                <ZAxis type="number" dataKey="sharpe" range={[15, 15]} />
                <RTooltip content={<CustomScatterTooltip />} />
                <Scatter name="Simulated" data={optResult.simulated_portfolios} fill="#4338ca" opacity={0.3} shape="circle" />
                <Scatter name="Current" data={[optResult.current]} fill="#ef4444" shape="circle" />
                <Scatter name="Max Sharpe" data={[optResult.max_sharpe]} fill="#10b981" shape="star" />
                <Scatter name="Min Vol" data={[optResult.min_volatility]} fill="#f59e0b" shape="triangle" />
              </ScatterChart>
            </ResponsiveContainer>
            
            {/* Chart Legend Labels overlays */}
            <div className="absolute bottom-2 right-2 flex flex-wrap items-center gap-3 text-[8px] bg-[#09090b]/80 backdrop-blur px-2 py-1 rounded border border-white/[0.08] pointer-events-none">
              <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 rounded-full bg-[#4338ca]" /> Simulations</span>
              <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 rounded-full bg-[#ef4444]" /> Current</span>
              <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 bg-[#10b981]" style={{clipPath: 'polygon(50% 0%, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%)'}} /> Max Sharpe</span>
              <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 bg-[#f59e0b]" style={{clipPath: 'polygon(50% 0%, 0% 100%, 100% 100%)'}} /> Min Vol</span>
            </div>
          </div>
        </div>

        {/* COMPARATIVE ANALYSIS & REBALANCE */}
        <div className="flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            {/* Comparison Metrics */}
            <div className="grid grid-cols-3 gap-2 text-center">
              <div className="bg-white/[0.02] border border-white/[0.04] p-2.5 rounded-lg">
                <p className="text-[8px] text-slate-500 uppercase tracking-wider mb-0.5">Annualized Return</p>
                <div className="text-xs font-bold text-slate-350">{current.return_pct}%</div>
                <div className="text-[10px] font-bold text-indigo-400 mt-0.5">→ {selected.return_pct}%</div>
              </div>
              <div className="bg-white/[0.02] border border-white/[0.04] p-2.5 rounded-lg">
                <p className="text-[8px] text-slate-500 uppercase tracking-wider mb-0.5">Annualized Volatility</p>
                <div className="text-xs font-bold text-slate-350">{current.volatility_pct}%</div>
                <div className="text-[10px] font-bold text-indigo-400 mt-0.5">→ {selected.volatility_pct}%</div>
              </div>
              <div className="bg-white/[0.02] border border-white/[0.04] p-2.5 rounded-lg">
                <p className="text-[8px] text-slate-500 uppercase tracking-wider mb-0.5">Sharpe Ratio</p>
                <div className="text-xs font-bold text-slate-350">{current.sharpe}</div>
                <div className="text-[10px] font-bold text-indigo-400 mt-0.5">→ {selected.sharpe}</div>
              </div>
            </div>

            {/* Weights Compare Table */}
            <div className="max-h-[120px] overflow-y-auto overflow-x-auto border border-white/[0.05] rounded-lg">
              <table className="w-full min-w-[280px] text-[10px] border-collapse">
                <thead>
                  <tr className="bg-white/[0.03] border-b border-white/[0.05] sticky top-0">
                    <th className="px-2.5 py-1.5 text-left text-[8px] text-slate-400 font-bold uppercase">Asset</th>
                    <th className="px-2.5 py-1.5 text-right text-[8px] text-slate-400 font-bold uppercase">Current Wt</th>
                    <th className="px-2.5 py-1.5 text-right text-[8px] text-slate-400 font-bold uppercase">Target Wt</th>
                    <th className="px-2.5 py-1.5 text-right text-[8px] text-slate-400 font-bold uppercase">Diff</th>
                  </tr>
                </thead>
                <tbody>
                  {selected.weights.map(w => {
                    const currW = current.weights.find(cw => cw.ticker === w.ticker)?.weight_pct ?? 0;
                    const diff = w.weight_pct - currW;
                    return (
                      <tr key={w.ticker} className="border-b border-white/[0.02] hover:bg-white/[0.01]">
                        <td className="px-2.5 py-1.5 font-bold text-white">{w.ticker_short}</td>
                        <td className="px-2.5 py-1.5 text-right text-slate-300">{currW}%</td>
                        <td className="px-2.5 py-1.5 text-right font-bold text-indigo-400">{w.weight_pct}%</td>
                        <td className={`px-2.5 py-1.5 text-right font-bold ${diff > 0 ? 'text-emerald-400' : diff < 0 ? 'text-rose-400' : 'text-slate-400'}`}>
                          {diff > 0 ? '+' : ''}{diff.toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Action button */}
          <button
            onClick={() => onRebalance(selected.weights)}
            className="w-full py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold rounded-lg transition-all shadow-md shadow-indigo-600/10 cursor-pointer flex items-center justify-center gap-1.5 border border-indigo-500/25"
          >
            Apply Optimized Weights (Auto-Scale Quantities)
          </button>
        </div>
      </div>
      
      <p className="text-[8px] text-slate-600 text-center leading-relaxed">
        Calculated using Markowitz Mean-Variance optimization assuming 252 annual trading days. Returns are based on historical 1Y prices. Rebalancing scales share quantities to align current capital with target weights based on last-traded stock prices.
      </p>
    </div>
  );
}

// ── Main component ────────────────────────────────────────────────────────────
const emptyRow = () => ({ id: Math.random().toString(), ticker: '', qty: '', buy_price: '' });

export default function PortfolioTracker() {
  const [portfolios, setPortfolios]       = useState(DEFAULT_PORTFOLIOS);
  const [activePortfolioId, setActivePortfolioId] = useState('main');
  const [rows, setRows]                   = useState([emptyRow()]);
  const [result, setResult]               = useState(null);
  const [loading, setLoading]             = useState(false);
  const [error, setError]                 = useState(null);
  const [advice, setAdvice]               = useState(null);
  const [advLoading, setAdvLoading]       = useState(false);
  const [showAdvisor, setShowAdvisor]     = useState(false);
  const [expandedTicker, setExpandedTicker] = useState(null);

  // Interactive Simulator States
  const [simTicker, setSimTicker] = useState('');
  const [simQty, setSimQty]       = useState('10');
  const [simPrice, setSimPrice]   = useState('');
  const [simResult, setSimResult] = useState(null);

  // Portfolio Optimizer States
  const [optResult, setOptResult] = useState(null);
  const [optLoading, setOptLoading] = useState(false);
  const [optError, setOptError] = useState(null);

  // Institutional Desks Tab State
  const [activeTab, setActiveTab] = useState('overview'); // 'overview' | 'xray' | 'loss_desk' | 'profit_desk' | 'stress_lab' | 'optimizer'
  const [intelDesk, setIntelDesk] = useState(null);
  const [intelLoading, setIntelLoading] = useState(false);
  const [intelError, setIntelError] = useState(null);

  // Persist to localStorage with multi-portfolio support
  const isHydratedRef = useRef(false);

  useEffect(() => {
    try {
      const savedMulti = JSON.parse(localStorage.getItem(MULTI_PORTFOLIO_KEY));
      if (savedMulti?.portfolios?.length) {
        setPortfolios(savedMulti.portfolios);
        const actId = savedMulti.activeId || savedMulti.portfolios[0].id;
        setActivePortfolioId(actId);
        const actP = savedMulti.portfolios.find(p => p.id === actId);
        if (actP?.rows?.length) {
          setRows(actP.rows);
        }
        isHydratedRef.current = true;
        return;
      }
      // Migration from single portfolio key
      const legacy = JSON.parse(localStorage.getItem(LEGACY_PORTFOLIO_KEY));
      if (legacy?.length) {
        const migrated = [
          { id: 'main', name: 'Main Wealth', rows: legacy },
          { id: 'growth', name: 'Alpha Growth', rows: [] },
          { id: 'dividend', name: 'Dividend Income', rows: [] },
        ];
        setPortfolios(migrated);
        setActivePortfolioId('main');
        setRows(legacy);
      }
    } catch {}
    isHydratedRef.current = true;
  }, []);

  // Sync rows back to active portfolio and localStorage (skip initial mount before hydration)
  useEffect(() => {
    if (!isHydratedRef.current) return;
    setPortfolios(prev => prev.map(p => p.id === activePortfolioId ? { ...p, rows } : p));
  }, [rows, activePortfolioId]);

  useEffect(() => {
    if (!isHydratedRef.current) return;
    try {
      localStorage.setItem(MULTI_PORTFOLIO_KEY, JSON.stringify({
        activeId: activePortfolioId,
        portfolios,
      }));
    } catch {}
  }, [portfolios, activePortfolioId]);

  const switchPortfolio = (targetId) => {
    if (targetId === activePortfolioId) return;
    const target = portfolios.find(p => p.id === targetId);
    setActivePortfolioId(targetId);
    setRows(target?.rows?.length ? target.rows : [emptyRow()]);
    setResult(null);
    setIntelDesk(null);
    setActiveTab('overview');
    setAdvice(null);
    setSimTicker('');
    setSimResult(null);
    setOptResult(null);
    setOptError(null);
  };

  const createNewPortfolio = () => {
    const name = window.prompt('Enter new portfolio name:', `Portfolio ${portfolios.length + 1}`);
    if (!name || !name.trim()) return;
    const newId = `port_${Date.now()}`;
    const newP = { id: newId, name: name.trim(), rows: [emptyRow()] };
    const nextList = [...portfolios, newP];
    setPortfolios(nextList);
    setActivePortfolioId(newId);
    setRows([emptyRow()]);
    setResult(null);
    setIntelDesk(null);
    setActiveTab('overview');
  };

  const renameActivePortfolio = () => {
    const cur = portfolios.find(p => p.id === activePortfolioId);
    const newName = window.prompt('Rename portfolio:', cur?.name || 'My Portfolio');
    if (!newName || !newName.trim()) return;
    setPortfolios(prev => prev.map(p => p.id === activePortfolioId ? { ...p, name: newName.trim() } : p));
  };

  const deleteActivePortfolio = () => {
    if (portfolios.length <= 1) {
      alert('You must have at least one portfolio.');
      return;
    }
    const cur = portfolios.find(p => p.id === activePortfolioId);
    if (!window.confirm(`Delete portfolio "${cur?.name}"? This cannot be undone.`)) return;
    const nextList = portfolios.filter(p => p.id !== activePortfolioId);
    const nextActive = nextList[0];
    setPortfolios(nextList);
    setActivePortfolioId(nextActive.id);
    setRows(nextActive.rows?.length ? nextActive.rows : [emptyRow()]);
    setResult(null);
    setIntelDesk(null);
  };

  const updateRow = (id, field, val) =>
    setRows(r => r.map(row => row.id === id ? { ...row, [field]: val } : row));

  const removeRow = (id) => setRows(r => r.filter(row => row.id !== id));

  const addRow = () => setRows(r => [...r, emptyRow()]);

  const validRows = useMemo(() => rows.filter(r => r.ticker && +r.qty > 0 && +r.buy_price > 0), [rows]);

  const fetchIntelligenceDesk = useCallback(async (customRows = null) => {
    const rowsToUse = (customRows && Array.isArray(customRows)) ? customRows : validRows;
    if (!rowsToUse.length) return;
    setIntelLoading(true);
    setIntelError(null);
    try {
      const res = await fetch(`${API_BASE_URL}/api/portfolio-intelligence-desk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          holdings: rowsToUse.map(r => ({
            ticker: r.ticker.trim().toUpperCase(),
            qty: +r.qty,
            buy_price: +r.buy_price,
          })),
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || 'Failed to fetch intelligence desk');
      setIntelDesk(json);
    } catch (e) {
      console.error("INTEL DESK ERROR:", e);
      setIntelError(e.message);
    } finally {
      setIntelLoading(false);
    }
  }, [validRows]);

  const loadDemo = () => {
    const demoHoldings = [
      { id: 1, ticker: 'HDFCBANK.NS', qty: '50', buy_price: '1680' },
      { id: 2, ticker: 'RELIANCE.NS', qty: '30', buy_price: '2950' },
      { id: 3, ticker: 'TCS.NS', qty: '15', buy_price: '4120' },
      { id: 4, ticker: 'INFY.NS', qty: '40', buy_price: '1620' },
      { id: 5, ticker: 'ITC.NS', qty: '120', buy_price: '435' },
    ];
    setRows(demoHoldings);
    setResult(null);
    setIntelDesk(null);
    setActiveTab('overview');
    setAdvice(null);
    setSimTicker('');
    setSimResult(null);
    setOptResult(null);
    setOptError(null);
  };

  const clearAll = () => {
    setRows([emptyRow()]);
    setResult(null);
    setIntelDesk(null);
    setActiveTab('overview');
    setAdvice(null);
    setSimTicker('');
    setSimResult(null);
    setOptResult(null);
    setOptError(null);
  };

  const analyze = useCallback(async (customRows = null) => {
    const rowsToUse = (customRows && Array.isArray(customRows)) ? customRows : validRows;
    if (!rowsToUse.length) return;
    setLoading(true); setError(null); setResult(null);
    console.log("Fetching from:", `${API_BASE_URL}/api/portfolio-analyze`);
    try {
      const res = await fetch(`${API_BASE_URL}/api/portfolio-analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          holdings: rowsToUse.map(r => ({
            ticker: r.ticker.trim().toUpperCase(),
            qty: +r.qty,
            buy_price: +r.buy_price,
          })),
        }),
      });
      console.log("Response status:", res.status);
      const json = await res.json();
      console.log("Response JSON:", json);
      if (!res.ok) {
        const errorMsg = typeof json.detail === 'string' ? json.detail : JSON.stringify(json.detail) || 'Analysis failed';
        throw new Error(errorMsg);
      }
      setResult(json);
      fetchIntelligenceDesk(rowsToUse);
    } catch (e) {
      console.error("ANALYZE ERROR:", e);
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [validRows, fetchIntelligenceDesk]);

  const runOptimization = useCallback(async () => {
    if (!validRows.length || validRows.length < 2) return;
    setOptLoading(true);
    setOptError(null);
    try {
      const res = await fetch(`${API_BASE_URL}/api/portfolio-optimize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          holdings: validRows.map(r => ({
            ticker: r.ticker.trim().toUpperCase(),
            qty: +r.qty,
            buy_price: +r.buy_price,
          })),
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || 'Optimization failed');
      setOptResult(json);
    } catch (e) {
      setOptError(e.message);
    } finally {
      setOptLoading(false);
    }
  }, [validRows]);

  useEffect(() => {
    if (result && result.holdings && result.holdings.length >= 2) {
      runOptimization();
    } else {
      setOptResult(null);
      setOptError(null);
    }
  }, [result, runOptimization]);

  const applyRebalance = (targetWeights) => {
    if (!result || !result.holdings || !targetWeights) return;
    const totalValue = result.summary.total_value;
    const newRows = rows.map(row => {
      const tickerClean = row.ticker.trim().toUpperCase();
      let targetPct = null;
      if (Array.isArray(targetWeights)) {
        const item = targetWeights.find(w => w.ticker === tickerClean);
        if (item) targetPct = item.weight_pct;
      } else if (typeof targetWeights === 'object') {
        if (targetWeights[tickerClean] !== undefined) {
          targetPct = targetWeights[tickerClean];
        } else {
          const shortTicker = tickerClean.replace('.NS', '').replace('.BO', '');
          for (const [k, v] of Object.entries(targetWeights)) {
            if (k.replace('.NS', '').replace('.BO', '') === shortTicker) {
              targetPct = v;
              break;
            }
          }
        }
      }

      const holdingObj = result.holdings.find(h => h.ticker === tickerClean);
      if (targetPct !== null && holdingObj && holdingObj.live_price > 0) {
        const targetVal = (Number(targetPct) / 100) * totalValue;
        const targetQty = Math.round(targetVal / holdingObj.live_price);
        return {
          ...row,
          qty: String(Math.max(1, targetQty))
        };
      }
      return row;
    });

    setRows(newRows);

    // Auto re-analyze!
    const validNewRows = newRows.filter(r => r.ticker && +r.qty > 0 && +r.buy_price > 0);
    analyze(validNewRows);
  };

  const getAdvice = useCallback(async () => {
    if (!validRows.length) return;
    setAdvLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/portfolio-insight`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          holdings: validRows.map(r => ({
            ticker: r.ticker.trim().toUpperCase(),
            qty: +r.qty,
            buy_price: +r.buy_price,
          })),
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || 'Failed');
      setAdvice(json);
    } catch (e) {
      console.error(e);
    } finally {
      setAdvLoading(false);
    }
  }, [validRows]);

  const calculateSimulation = () => {
    const h = result?.holdings?.find(item => item.ticker === simTicker);
    if (!h) return;
    const addQty = parseFloat(simQty);
    const addPrice = parseFloat(simPrice);
    if (isNaN(addQty) || isNaN(addPrice) || addQty <= 0 || addPrice <= 0) return;

    const totalCost = h.cost;
    const currentQty = h.qty;
    const newQty = currentQty + addQty;
    const newTotalCost = totalCost + (addQty * addPrice);
    const newAvg = newTotalCost / newQty;
    const reductionPct = ((h.buy_price - newAvg) / h.buy_price) * 100;

    setSimResult({
      currAvg: h.buy_price.toLocaleString('en-IN'),
      newAvg: newAvg.toLocaleString('en-IN', { maximumFractionDigits: 2 }),
      reductionPct: reductionPct.toFixed(2),
      additionalCost: (addQty * addPrice).toLocaleString('en-IN'),
    });
  };

  const exportToCSV = () => {
    if (!result?.holdings?.length) return;
    const headers = ['Stock', 'Qty', 'Buy Price', 'LTP', 'Day Change %', 'Day P&L', 'Cost', 'Current Value', 'P&L', 'Return %', 'Weight %', 'PE', 'PB', 'Div Yield %'];
    const rowsData = result.holdings.map(h => [
      h.ticker,
      h.qty,
      h.buy_price,
      h.live_price,
      h.day_change_pct != null ? h.day_change_pct : (h.change_pct || 0),
      h.day_pnl != null ? h.day_pnl : 0,
      h.cost,
      h.curr_value,
      h.pnl,
      h.pnl_pct,
      h.weight_pct,
      h.pe != null ? h.pe : '',
      h.pb != null ? h.pb : '',
      h.dividend_yield != null ? h.dividend_yield : 0,
    ]);
    
    const csvContent = "data:text/csv;charset=utf-8," 
      + [headers.join(','), ...rowsData.map(e => e.join(','))].join('\n');
      
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    const activeName = (portfolios.find(p => p.id === activePortfolioId)?.name || 'portfolio').toLowerCase().replace(/\s+/g, '_');
    link.setAttribute("download", `${activeName}_analysis_${new Date().toISOString().split('T')[0]}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleCSVImport = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const text = event.target?.result;
        if (!text) return;
        const lines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
        if (lines.length < 2) {
          alert('CSV file is empty or has no data rows.');
          return;
        }

        const parseCSVLine = (line) => {
          const res = [];
          let cur = '';
          let inQuotes = false;
          for (let i = 0; i < line.length; i++) {
            const char = line[i];
            if (char === '"') inQuotes = !inQuotes;
            else if (char === ',' && !inQuotes) {
              res.push(cur.trim().replace(/^["']|["']$/g, ''));
              cur = '';
            } else {
              cur += char;
            }
          }
          res.push(cur.trim().replace(/^["']|["']$/g, ''));
          return res;
        };

        const headers = parseCSVLine(lines[0]).map(h => h.toLowerCase().replace(/[^a-z0-9]/g, ' '));
        // Match Zerodha, Groww, AngelOne, Upstox, ICICI, etc.
        const symIdx = headers.findIndex(h =>
          h.includes('symbol') || h.includes('ticker') || h.includes('instrument') ||
          h.includes('stock') || h.includes('scrip') || h.includes('trading symbol')
        );
        const qtyIdx = headers.findIndex(h =>
          h.includes('qty') || h.includes('quantity') || h.includes('shares') ||
          h.includes('units') || h.includes('volume') || h.includes('holding')
        );
        const priceIdx = headers.findIndex(h =>
          h.includes('buy price') || h.includes('buy avg') || h.includes('avg cost') ||
          h.includes('average price') || h.includes('avg price') || h.includes('buy rate') ||
          h.includes('price') || h.includes('cost') || h.includes('rate')
        );

        if (symIdx === -1 || qtyIdx === -1 || priceIdx === -1) {
          alert('Could not auto-detect columns. Please ensure your CSV has headers for Symbol/Stock, Quantity/Qty, and Buy/Average Price.');
          return;
        }

        const newRows = [];
        let nextId = Date.now();
        for (let i = 1; i < lines.length; i++) {
          const cols = parseCSVLine(lines[i]);
          if (cols.length <= Math.max(symIdx, qtyIdx, priceIdx)) continue;
          let sym = cols[symIdx]?.trim().toUpperCase();
          // Remove currency symbols, commas, quotes
          const cleanVal = (v) => v ? v.replace(/[₹$Rs,\s]/gi, '') : '';
          const qty = cleanVal(cols[qtyIdx]);
          const price = cleanVal(cols[priceIdx]);

          if (!sym || !qty || !price || isNaN(qty) || isNaN(price) || +qty <= 0 || +price <= 0) continue;

          // Clean common broker suffixes like -EQ, -BE, -SM, or prefix NSE:/BSE:
          sym = sym.replace(/^(NSE|BSE):/i, '');
          sym = sym.replace(/-(EQ|BE|SM|BZ|BL|GS)$/i, '');
          sym = sym.trim();

          if (!sym.endsWith('.NS') && !sym.endsWith('.BO') && !sym.startsWith('^') && !sym.includes('.')) {
            sym = `${sym}.NS`;
          }

          newRows.push({
            id: nextId++,
            ticker: sym,
            qty: String(qty),
            buy_price: String(price),
          });
        }

        if (newRows.length === 0) {
          alert('No valid rows found in CSV. Please verify rows have valid ticker symbol, quantity, and buy price.');
          return;
        }

        setRows(newRows);
        setResult(null);
        setAdvice(null);
        setSimTicker('');
        setSimResult(null);
        setOptResult(null);
        setOptError(null);
      } catch (err) {
        alert('Failed to parse CSV file. Please check file format.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const s   = result?.summary;
  const risk = result?.risk;

  return (
    <>
    <div className="min-h-screen bg-transparent text-white" style={{ fontFamily: 'var(--font-inter, Inter, sans-serif)' }}>
      <Header />
      {/* Header */}
      <div className="border-b border-white/[0.06] px-6 py-4 flex items-center gap-3">
        <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-indigo-500/20 to-purple-500/20 border border-indigo-500/20 flex items-center justify-center">
          <Briefcase className="h-4 w-4 text-indigo-400" />
        </div>
        <div>
          <h1 className="text-base font-bold text-white">Portfolio Tracker</h1>
          <p className="text-[11px] text-slate-400">Track holdings · Live P&L · Risk analytics</p>
        </div>
      </div>

      <div className="max-w-5xl mx-auto px-4 py-6 space-y-6">

        {/* Multi-Portfolio Switcher Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 bg-white/[0.02] border border-white/[0.06] p-2.5 rounded-xl">
          <div className="flex items-center gap-1.5 overflow-x-auto scrollbar-none py-0.5">
            <div className="flex items-center gap-1 text-[11px] font-bold text-slate-400 mr-2 px-1">
              <Briefcase className="h-3.5 w-3.5 text-indigo-400" />
              <span>Portfolios:</span>
            </div>
            {portfolios.map(p => {
              const isActive = p.id === activePortfolioId;
              const count = (isActive ? validRows : (p.rows?.filter(r => r.ticker && +r.qty > 0 && +r.buy_price > 0) || [])).length;
              return (
                <button
                  key={p.id}
                  onClick={() => switchPortfolio(p.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition cursor-pointer whitespace-nowrap ${
                    isActive
                      ? 'bg-indigo-600/30 border border-indigo-500/50 text-white shadow-sm'
                      : 'bg-white/[0.02] hover:bg-white/[0.05] border border-white/[0.05] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span>{p.name}</span>
                  <span className={`text-[10px] px-1.5 py-0.2 rounded-full ${
                    isActive ? 'bg-indigo-500/30 text-indigo-200' : 'bg-white/[0.05] text-slate-500'
                  }`}>
                    {count}
                  </span>
                </button>
              );
            })}
            <button
              onClick={createNewPortfolio}
              className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-white/[0.02] hover:bg-indigo-500/20 border border-dashed border-white/[0.15] hover:border-indigo-500/50 text-slate-400 hover:text-indigo-300 flex items-center gap-1.5 transition cursor-pointer"
              title="Create new named portfolio"
            >
              <FolderPlus className="h-3.5 w-3.5" />
              <span>New</span>
            </button>
          </div>

          <div className="flex items-center gap-2 ml-auto">
            <button
              onClick={renameActivePortfolio}
              className="p-1.5 rounded-lg hover:bg-white/[0.06] text-slate-400 hover:text-slate-200 text-xs flex items-center gap-1 transition cursor-pointer"
              title="Rename current portfolio"
            >
              <Edit2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline text-[11px]">Rename</span>
            </button>
            {portfolios.length > 1 && (
              <button
                onClick={deleteActivePortfolio}
                className="p-1.5 rounded-lg hover:bg-rose-500/20 text-slate-500 hover:text-rose-400 text-xs flex items-center gap-1 transition cursor-pointer"
                title="Delete current portfolio"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline text-[11px]">Delete</span>
              </button>
            )}
          </div>
        </div>

        {/* Holdings input table */}
        <div className="rounded-xl bg-white/[0.02] border border-white/[0.06]">
          <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.05]">
            <p className="text-[11px] font-bold text-white uppercase tracking-wider">Your Holdings</p>
            <p className="text-[10px] text-slate-450">{validRows.length} valid · max 15</p>
          </div>

          {/* Column headers (hidden on mobile, shown on sm:) */}
          <div className="hidden sm:grid grid-cols-[2fr_90px_120px_36px] gap-3 px-4 py-2 border-b border-white/[0.04]">
            <p className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">Stock</p>
            <p className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">Qty</p>
            <p className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">Buy Price (₹)</p>
            <div />
          </div>

          {/* Rows: Card layout on mobile, table row on sm: */}
          <div className="divide-y divide-white/[0.03]">
            {rows.map((row) => (
              <div key={row.id} className="p-3 sm:px-4 sm:py-3 flex flex-col sm:grid sm:grid-cols-[2fr_90px_120px_36px] gap-2.5 sm:gap-3 sm:items-center">
                <div className="w-full">
                  <span className="sm:hidden text-[9px] text-slate-400 font-bold uppercase tracking-wider block mb-1">Stock</span>
                  <TickerSearch value={row.ticker} onChange={v => updateRow(row.id, 'ticker', v)} />
                </div>
                <div className="flex sm:contents items-end sm:items-center gap-2">
                  <div className="flex-1 sm:w-auto">
                    <span className="sm:hidden text-[9px] text-slate-400 font-bold uppercase tracking-wider block mb-1">Qty</span>
                    <input
                      type="number" min="0" value={row.qty}
                      onChange={e => updateRow(row.id, 'qty', e.target.value)}
                      placeholder="10"
                      className="px-2.5 py-1.5 bg-white/[0.04] border border-white/[0.08] rounded-lg text-xs text-white placeholder-slate-600 outline-none focus:border-indigo-500/50 w-full"
                    />
                  </div>
                  <div className="flex-1 sm:w-auto">
                    <span className="sm:hidden text-[9px] text-slate-400 font-bold uppercase tracking-wider block mb-1">Buy Price (₹)</span>
                    <input
                      type="number" min="0" value={row.buy_price}
                      onChange={e => updateRow(row.id, 'buy_price', e.target.value)}
                      placeholder="1500"
                      className="px-2.5 py-1.5 bg-white/[0.04] border border-white/[0.08] rounded-lg text-xs text-white placeholder-slate-600 outline-none focus:border-indigo-500/50 w-full"
                    />
                  </div>
                  <div className="sm:self-center">
                    <button onClick={() => removeRow(row.id)}
                      className="h-8 w-8 sm:h-7 sm:w-7 flex items-center justify-center rounded-lg hover:bg-rose-500/10 text-slate-500 hover:text-rose-400 transition cursor-pointer"
                      title="Remove stock"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Actions */}
          <div className="flex items-center gap-4 px-4 py-3 border-t border-white/[0.05] flex-wrap">
            <button onClick={addRow}
              className="flex items-center gap-1.5 text-[11px] text-slate-300 hover:text-white transition cursor-pointer">
              <Plus className="h-3.5 w-3.5" /> Add stock
            </button>
            <button onClick={loadDemo}
              className="flex items-center gap-1.5 text-[11px] text-slate-350 hover:text-indigo-300 transition cursor-pointer">
              <Sparkles className="h-3.5 w-3.5 text-indigo-400" /> Load Demo
            </button>
            <label className="flex items-center gap-1.5 text-[11px] text-slate-350 hover:text-emerald-300 transition cursor-pointer" title="Import holdings from Zerodha, Groww, AngelOne, or CSV">
              <Upload className="h-3.5 w-3.5 text-emerald-400" /> Import CSV
              <input
                type="file"
                accept=".csv"
                className="hidden"
                onChange={handleCSVImport}
              />
            </label>
            <button onClick={clearAll}
              className="flex items-center gap-1.5 text-[11px] text-slate-350 hover:text-rose-400 transition cursor-pointer">
              <Trash2 className="h-3.5 w-3.5" /> Clear All
            </button>
            <button
              onClick={analyze}
              disabled={loading || !validRows.length}
              className="sm:ml-auto flex items-center gap-2 px-5 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-bold rounded-lg transition cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              {loading ? 'Analysing…' : 'Analyse Portfolio'}
            </button>
          </div>
        </div>

        {/* Error */}
        {error && (
          <div className="flex items-start gap-3 p-4 bg-rose-500/10 border border-rose-500/20 rounded-xl text-rose-400 text-sm">
            <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {/* Results */}
        {result && (
          <>
            {/* Summary banner */}
            <div className={`rounded-xl border p-4 sm:p-5 ${pBg(s.total_pnl_pct)}`}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-[10px] text-slate-300 uppercase tracking-wider font-bold mb-1">Total Portfolio Value</p>
                  <p className="text-3xl font-black text-white">{fmtINR(s.total_value)}</p>
                  <div className="flex flex-wrap items-center gap-4 mt-2">
                    {/* Total P&L */}
                    <div className="flex items-center gap-1.5">
                      {s.total_pnl >= 0 ? <TrendingUp className="h-4 w-4 text-emerald-400" /> : <TrendingDown className="h-4 w-4 text-rose-400" />}
                      <span className="text-[11px] text-slate-400">Total:</span>
                      <span className={`text-sm font-bold ${pColor(s.total_pnl)}`}>
                        {pSign(s.total_pnl)}{fmtINR(s.total_pnl)} ({pSign(s.total_pnl_pct)}{fmt(s.total_pnl_pct)}%)
                      </span>
                    </div>
                    {/* Day P&L */}
                    <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-black/40 border border-white/[0.06]">
                      <span className="text-[10px] uppercase tracking-wider text-slate-400 font-bold">Today:</span>
                      <span className={`text-xs font-bold ${pColor(s.total_day_pnl || 0)}`}>
                        {pSign(s.total_day_pnl || 0)}{fmtINR(s.total_day_pnl || 0)} ({pSign(s.total_day_pnl_pct || 0)}{fmt(s.total_day_pnl_pct || 0)}%)
                      </span>
                    </div>
                  </div>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-right">
                  <div>
                    <p className="text-[9px] text-slate-400 uppercase tracking-wider">Invested</p>
                    <p className="text-sm font-bold text-slate-200">{fmtINR(s.total_cost)}</p>
                  </div>
                  <div>
                    <p className="text-[9px] text-slate-400 uppercase tracking-wider">Holdings</p>
                    <p className="text-sm font-bold text-slate-200">{s.num_holdings}</p>
                  </div>
                  {result.dividend_stream?.projected_annual_cashflow > 0 && (
                    <div className="hidden sm:block">
                      <p className="text-[9px] text-slate-400 uppercase tracking-wider">Est. Dividends</p>
                      <p className="text-sm font-bold text-cyan-300">₹{Math.round(result.dividend_stream.projected_annual_cashflow).toLocaleString('en-IN')}/yr</p>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Institutional Desks Navigation Bar */}
            <div className="flex items-center gap-1.5 p-1 bg-white/[0.03] border border-white/[0.06] rounded-xl overflow-x-auto scrollbar-none">
              <button
                onClick={() => setActiveTab('overview')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'overview'
                    ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Briefcase className="h-3.5 w-3.5" />
                Holdings & P&L
              </button>

              <button
                onClick={() => setActiveTab('xray')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'xray'
                    ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Activity className="h-3.5 w-3.5 text-cyan-400" />
                Portfolio X-Ray & Dividends
                {result?.dividend_stream?.projected_annual_cashflow > 0 && (
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-cyan-500/20 text-cyan-200 border border-cyan-500/30">
                    ₹{Math.round(result.dividend_stream.projected_annual_cashflow).toLocaleString('en-IN')}/yr
                  </span>
                )}
              </button>

              <button
                onClick={() => setActiveTab('loss_desk')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'loss_desk'
                    ? 'bg-rose-600 text-white shadow-lg shadow-rose-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />
                Capital Defense & Loss Desk
                {intelDesk?.summary?.loss_holdings_count > 0 && (
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-rose-500/20 text-rose-300 border border-rose-500/30">
                    {intelDesk.summary.loss_holdings_count}
                  </span>
                )}
              </button>

              <button
                onClick={() => setActiveTab('profit_desk')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'profit_desk'
                    ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <TrendingUp className="h-3.5 w-3.5 text-emerald-400" />
                Alpha Harvest & Profit Desk
                {intelDesk?.summary?.profit_holdings_count > 0 && (
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                    {intelDesk.summary.profit_holdings_count}
                  </span>
                )}
              </button>

              <button
                onClick={() => setActiveTab('stress_lab')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'stress_lab'
                    ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Flame className="h-3.5 w-3.5 text-purple-400" />
                Macro Stress Lab
              </button>

              <button
                onClick={() => setActiveTab('monte_carlo')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'monte_carlo'
                    ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                Monte Carlo Wealth
              </button>

              <button
                onClick={() => setActiveTab('tax_desk')}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                  activeTab === 'tax_desk'
                    ? 'bg-amber-600 text-white shadow-lg shadow-amber-600/20'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Scale className="h-3.5 w-3.5 text-amber-400" />
                Capital Gains &amp; Tax
              </button>

              {result.holdings.length >= 2 && (
                <button
                  onClick={() => setActiveTab('optimizer')}
                  className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap cursor-pointer ${
                    activeTab === 'optimizer'
                      ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/20'
                      : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                  }`}
                >
                  <Sliders className="h-3.5 w-3.5 text-indigo-400" />
                  Portfolio Optimizer
                </button>
              )}
            </div>

            {/* Overview Tab Content */}
            {activeTab === 'overview' && (
              <>
            {/* Holdings table */}
            <div className="rounded-xl bg-white/[0.02] border border-white/[0.06] overflow-x-auto">
              <div className="px-4 py-3 border-b border-white/[0.05] flex items-center justify-between">
                <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider">Position Breakdown</p>
                <button
                  onClick={exportToCSV}
                  className="text-[10px] font-bold text-indigo-400 hover:text-indigo-300 flex items-center gap-1 cursor-pointer bg-transparent border-none outline-none"
                >
                  📥 Export CSV
                </button>
              </div>
              <table className="w-full text-[11px] min-w-[680px]">
                <thead>
                  <tr className="border-b border-white/[0.04]">
                    {['Stock','Qty','Buy @','LTP','Day Chg','Invested','Value','P&L','Return','Wt%'].map(h => (
                      <th key={h} className="px-3 py-2 text-left text-[9px] text-slate-400 font-bold uppercase tracking-wider whitespace-nowrap">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.holdings.map((h, i) => (
                    <React.Fragment key={h.ticker}>
                      <tr
                        onClick={() => setExpandedTicker(expandedTicker === h.ticker ? null : h.ticker)}
                        className={`border-b border-white/[0.03] hover:bg-white/[0.02] transition cursor-pointer select-none ${expandedTicker === h.ticker ? 'bg-white/[0.02]' : ''}`}
                      >
                        <td className="px-3 py-2.5">
                          <div className="flex items-start gap-2">
                            <span className="h-2 w-2 rounded-full shrink-0 mt-1" style={{ background: CHART_COLORS[i % CHART_COLORS.length] }} />
                            <div>
                              <span className="font-bold text-white block leading-tight">{h.ticker.replace('.NS','').replace('.BO','')}</span>
                              {h.company_name && h.company_name !== h.ticker && (
                                <span className="text-[9px] text-slate-400 block leading-tight truncate max-w-[120px]">{h.company_name}</span>
                              )}
                            </div>
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-slate-100">{h.qty}</td>
                        <td className="px-3 py-2.5 text-slate-100">₹{h.buy_price != null ? h.buy_price.toLocaleString('en-IN') : '—'}</td>
                        <td className="px-3 py-2.5 text-slate-100 font-medium">
                          <div>₹{h.live_price != null ? h.live_price.toLocaleString('en-IN') : '—'}</div>
                          {h.price_date && (
                            <div className="text-[8px] text-slate-500 font-mono mt-0.5 leading-none" title="Last trade time on exchange">
                              {fmtPriceDate(h.price_date)}
                            </div>
                          )}
                        </td>
                        <td className={`px-3 py-2.5 font-semibold ${pColor(h.day_change_pct != null ? h.day_change_pct : (h.change_pct || 0))}`}>
                          <div>{pSign(h.day_change_pct != null ? h.day_change_pct : (h.change_pct || 0))}{fmt(h.day_change_pct != null ? h.day_change_pct : (h.change_pct || 0))}%</div>
                          <div className="text-[9px] opacity-75 font-mono">
                            {pSign(h.day_pnl || 0)}{fmtINR(h.day_pnl || 0)}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 text-slate-300">{fmtINR(h.cost)}</td>
                        <td className="px-3 py-2.5 text-slate-100 font-medium">{fmtINR(h.curr_value)}</td>
                        <td className={`px-3 py-2.5 font-bold ${pColor(h.pnl)}`}>
                          {pSign(h.pnl)}{fmtINR(h.pnl)}
                        </td>
                        <td className={`px-3 py-2.5 font-bold ${pColor(h.pnl_pct)}`}>
                          {pSign(h.pnl_pct)}{fmt(h.pnl_pct)}%
                        </td>
                        <td className="px-3 py-2.5 text-slate-350">{h.weight_pct}%</td>
                      </tr>
                      {expandedTicker === h.ticker && (
                        <tr className="bg-white/[0.01]">
                          <td colSpan={10} className="px-4 py-3.5 border-b border-white/[0.04] bg-[#0c0c12]/40">
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                              {/* 52-Week Range indicator */}
                              <div className="space-y-2.5">
                                <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">52-Week Price Range</p>
                                <div className="flex justify-between items-center text-[10px] text-slate-300">
                                  <span>52w Low: <span className="font-bold text-white">₹{h.low_52w?.toLocaleString('en-IN') || 'N/A'}</span></span>
                                  <span>52w High: <span className="font-bold text-white">₹{h.high_52w?.toLocaleString('en-IN') || 'N/A'}</span></span>
                                </div>
                                {/* Progress bar representing range */}
                                <div className="relative h-2 w-full bg-white/[0.06] rounded-full overflow-hidden">
                                  {h.high_52w && h.low_52w && (
                                    (() => {
                                      const range = h.high_52w - h.low_52w;
                                      const pct = range > 0 ? ((h.live_price - h.low_52w) / range * 100) : 50;
                                      return (
                                        <div
                                          className="absolute top-0 bottom-0 left-0 bg-gradient-to-r from-indigo-500 to-violet-500 rounded-full"
                                          style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                                        />
                                      );
                                    })()
                                  )}
                                </div>
                                <div className="flex justify-between items-center text-[9px] text-slate-400">
                                  <span>
                                    From 52w Low:{' '}
                                    <span className="text-emerald-400 font-bold">
                                      {h.low_52w > 0 && h.live_price != null
                                        ? `+${(((h.live_price - h.low_52w) / h.low_52w) * 100).toFixed(1)}%`
                                        : '—'}
                                    </span>
                                  </span>
                                  <span>
                                    From 52w High:{' '}
                                    <span className="text-rose-400 font-bold">
                                      {h.high_52w > 0 && h.live_price != null
                                        ? `${(((h.live_price - h.high_52w) / h.high_52w) * 100).toFixed(1)}%`
                                        : '—'}
                                    </span>
                                  </span>
                                </div>
                              </div>

                              {/* AI & Technical Insights if available */}
                              <div className="space-y-1.5 text-[10px] text-slate-300">
                                <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider mb-2">Technical & AI Intelligence</p>
                                {(() => {
                                  const ins = advice?.insights?.find(item => item.ticker === h.ticker);
                                  if (ins) {
                                    const signalColor = ins.signal === 'OVERSOLD' ? 'text-emerald-400' : ins.signal === 'OVERBOUGHT' ? 'text-rose-400' : 'text-slate-400';
                                    return (
                                      <div className="space-y-2">
                                        <div className="grid grid-cols-2 gap-4">
                                          <div>
                                            <span className="text-slate-500 uppercase text-[9px] font-bold block mb-0.5">RSI (14) Signal</span>
                                            <span className={`font-black ${signalColor}`}>{ins.rsi || 'N/A'} ({ins.signal})</span>
                                          </div>
                                          <div>
                                            <span className="text-slate-500 uppercase text-[9px] font-bold block mb-0.5">News Sentiment</span>
                                            <span className={`font-black ${ins.news_sentiment > 0.1 ? 'text-emerald-400' : ins.news_sentiment < -0.1 ? 'text-rose-400' : 'text-slate-400'}`}>{ins.news_sentiment}</span>
                                          </div>
                                        </div>
                                        <div>
                                          <span className="text-slate-500 uppercase text-[9px] font-bold block mb-0.5">AI Action Advice</span>
                                          <span className="text-white font-medium">{ins.rec_reason}</span>
                                        </div>
                                      </div>
                                    );
                                  }
                                  return (
                                    <p className="text-slate-500 italic mt-2">Click &quot;Get Advice&quot; on the Recovery Advisor card below to load sentiment, RSI, and recovery recommendations for this position.</p>
                                  );
                                })()}
                              </div>

                              {/* Fundamental Valuation & Dividend Ratios */}
                              <div className="col-span-1 md:col-span-2 pt-2 border-t border-white/[0.04]">
                                <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider mb-2">Fundamental Valuation & Dividends</p>
                                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                                  <div className="bg-white/[0.03] p-2 rounded-lg border border-white/[0.05]">
                                    <span className="text-[8px] text-slate-400 uppercase font-bold block mb-0.5">P/E Ratio</span>
                                    <span className="text-[11px] font-bold text-white">{h.pe != null ? fmt(h.pe) : 'N/A'}</span>
                                  </div>
                                  <div className="bg-white/[0.03] p-2 rounded-lg border border-white/[0.05]">
                                    <span className="text-[8px] text-slate-400 uppercase font-bold block mb-0.5">P/B Ratio</span>
                                    <span className="text-[11px] font-bold text-white">{h.pb != null ? fmt(h.pb) : 'N/A'}</span>
                                  </div>
                                  <div className="bg-white/[0.03] p-2 rounded-lg border border-white/[0.05]">
                                    <span className="text-[8px] text-slate-400 uppercase font-bold block mb-0.5">ROE</span>
                                    <span className="text-[11px] font-bold text-emerald-400">{h.roe != null ? `${fmt(h.roe)}%` : 'N/A'}</span>
                                  </div>
                                  <div className="bg-white/[0.03] p-2 rounded-lg border border-white/[0.05]">
                                    <span className="text-[8px] text-slate-400 uppercase font-bold block mb-0.5">Dividend Yield</span>
                                    <span className="text-[11px] font-bold text-cyan-300">{h.dividend_yield != null ? `${fmt(h.dividend_yield)}%` : '0.00%'}</span>
                                  </div>
                                </div>

                                {/* Quick Navigation Shortcuts */}
                                <div className="col-span-1 md:col-span-2 pt-2 flex items-center justify-between flex-wrap gap-2">
                                  <div className="flex items-center gap-2">
                                    <a
                                      href={`/intraday?ticker=${encodeURIComponent(h.ticker)}`}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="px-2.5 py-1 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/30 text-cyan-300 text-[10px] font-bold flex items-center gap-1 transition"
                                      title="Open in Intraday Microstructure Terminal"
                                    >
                                      <Zap className="h-3 w-3 text-cyan-400" />
                                      Intraday Trading Desk
                                    </a>
                                    <a
                                      href={`/?ticker=${encodeURIComponent(h.ticker)}`}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="px-2.5 py-1 rounded-lg bg-indigo-500/10 hover:bg-indigo-500/20 border border-indigo-500/30 text-indigo-300 text-[10px] font-bold flex items-center gap-1 transition"
                                      title="Open StockIQ Pro ML Predictions & Deep Memo"
                                    >
                                      <Target className="h-3 w-3 text-indigo-400" />
                                      Deep Stock Research Memo
                                    </a>
                                  </div>
                                  <span className="text-[10px] text-slate-500">
                                    Sector: <strong className="text-slate-300">{h.sector || 'Diversified'}</strong>
                                  </span>
                                </div>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Charts row */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <AllocationPie holdings={result.holdings} />
              <SectorAllocation holdings={result.holdings} />
              {risk && !risk.error && (
                <div className="rounded-xl bg-white/[0.03] border border-white/[0.06] p-4 space-y-3">
                  <p className="text-[10px] font-bold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                    <ShieldAlert className="h-3.5 w-3.5 text-amber-400" /> Portfolio Risk
                  </p>
                  {[
                    { label: 'Annual Volatility', value: risk.ann_volatility_pct != null ? `${fmt(risk.ann_volatility_pct)}%` : 'N/A' },
                    { label: 'Portfolio Beta', value: risk.beta != null ? fmt(risk.beta, 2) : 'N/A', sub: 'volatility relative to market', accent: risk.beta > 1.25 ? 'text-amber-400' : 'text-emerald-400' },
                    { label: 'Sharpe Ratio', value: fmt(risk.sharpe_ratio, 3), accent: risk.sharpe_ratio >= 1 ? 'text-emerald-400' : 'text-amber-400' },
                    { label: 'VaR 95% (1-day)', value: risk.var_95_rupees != null ? fmtINR(Math.abs(risk.var_95_rupees)) : 'N/A', sub: 'max expected daily loss', accent: 'text-rose-400' },
                    { label: 'VaR 99% (1-day)', value: risk.var_99_rupees != null ? fmtINR(Math.abs(risk.var_99_rupees)) : 'N/A', sub: 'worst-case daily loss', accent: 'text-rose-505' },
                    { label: 'Max Drawdown', value: risk.max_drawdown_pct != null ? `${fmt(risk.max_drawdown_pct)}%` : 'N/A', accent: 'text-rose-400' },
                  ].map(item => (
                    <div key={item.label} className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-[10px] text-slate-350">{item.label}</p>
                        {item.sub && <p className="text-[9px] text-slate-500">{item.sub}</p>}
                      </div>
                      <span className={`text-[11px] font-bold ${item.accent || 'text-white'}`}>{item.value}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* 1Y price chart */}
            {Object.keys(result.price_history || {}).length > 0 && (
              <PriceHistoryChart history={result.price_history} holdings={result.holdings} />
            )}

            {/* Correlation heatmap */}
            {risk?.correlation_pairs?.length > 0 && (
              <CorrelationHeatmap
                pairs={risk.correlation_pairs}
                tickers={result.holdings.map(h => h.ticker)}
              />
            )}

            {/* Portfolio Optimizer */}
            {result.holdings.length >= 2 && (
              <PortfolioOptimizer
                optResult={optResult}
                loading={optLoading}
                error={optError}
                onRebalance={applyRebalance}
              />
            )}

            {/* What-If Averaging Simulator */}
            <div className="rounded-xl bg-white/[0.02] border border-white/[0.06] p-4">
              <div className="flex items-center gap-2 mb-3">
                <Plus className="h-4.5 w-4.5 text-indigo-400" />
                <p className="text-sm font-bold text-white">Interactive Averaging Simulator</p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end">
                <div>
                  <label className="block text-[9px] text-slate-400 font-bold uppercase mb-1.5">Select Stock</label>
                  <select
                    value={simTicker}
                    onChange={e => {
                      const t = e.target.value;
                      setSimTicker(t);
                      const h = result.holdings.find(item => item.ticker === t);
                      if (h) {
                        setSimPrice(String(h.live_price));
                        setSimQty('10');
                        setSimResult(null);
                      }
                    }}
                    className="w-full px-3 py-1.5 bg-[#0a0a0f] border border-white/[0.08] rounded-lg text-xs text-white outline-none focus:border-indigo-500/50 appearance-none cursor-pointer"
                  >
                    <option value="" className="bg-[#0a0a0f] text-slate-450">Choose...</option>
                    {result.holdings.map(h => (
                      <option key={h.ticker} value={h.ticker} className="bg-[#0a0a0f] text-white">
                        {h.ticker.replace('.NS','')}
                      </option>
                    ))}
                  </select>
                </div>
                
                <div>
                  <label className="block text-[9px] text-slate-400 font-bold uppercase mb-1.5">Buy Quantity</label>
                  <input
                    type="number"
                    min="1"
                    value={simQty}
                    onChange={e => { setSimQty(e.target.value); setSimResult(null); }}
                    placeholder="e.g. 10"
                    className="w-full px-3 py-1.5 bg-white/[0.04] border border-white/[0.08] rounded-lg text-xs text-white outline-none focus:border-indigo-500/50"
                  />
                </div>

                <div>
                  <label className="block text-[9px] text-slate-400 font-bold uppercase mb-1.5">Buy Price (₹)</label>
                  <input
                    type="number"
                    min="0.1"
                    value={simPrice}
                    onChange={e => { setSimPrice(e.target.value); setSimResult(null); }}
                    placeholder="LTP or limit price"
                    className="w-full px-3 py-1.5 bg-white/[0.04] border border-white/[0.08] rounded-lg text-xs text-white outline-none focus:border-indigo-500/50"
                  />
                </div>

                <div>
                  <button
                    onClick={calculateSimulation}
                    disabled={!simTicker || !simQty || !simPrice}
                    className="w-full px-4 py-2 bg-[#1f1f2e] hover:bg-[#2a2a3d] text-white text-xs font-bold rounded-lg transition disabled:opacity-40 cursor-pointer border border-white/[0.06]"
                  >
                    Calculate
                  </button>
                </div>
              </div>

              {simResult && (
                <div className="mt-4 p-3 bg-white/[0.02] border border-white/[0.05] rounded-lg grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                  <div>
                    <p className="text-[8px] text-slate-400 uppercase mb-0.5 font-bold">Current Average</p>
                    <p className="text-xs font-bold text-white">₹{simResult.currAvg}</p>
                  </div>
                  <div>
                    <p className="text-[8px] text-slate-400 uppercase mb-0.5 font-bold">New Average Cost</p>
                    <p className="text-xs font-bold text-emerald-400 font-bold">₹{simResult.newAvg}</p>
                  </div>
                  <div>
                    <p className="text-[8px] text-slate-400 uppercase mb-0.5 font-bold">Cost Reduced By</p>
                    <p className="text-xs font-bold text-emerald-400 font-bold">{simResult.reductionPct}%</p>
                  </div>
                  <div>
                    <p className="text-[8px] text-slate-400 uppercase mb-0.5 font-bold">Additional Capital</p>
                    <p className="text-xs font-bold text-white">₹{simResult.additionalCost}</p>
                  </div>
                </div>
              )}
            </div>

            {/* Smart Capital Advisor CTA — show when any holding is in loss */}
            {result.holdings.some(h => h.pnl_pct < -0.5) && (
              <div className="rounded-xl border border-violet-500/25 bg-gradient-to-br from-violet-500/8 to-indigo-500/5 p-4 flex items-center gap-4">
                <div className="h-10 w-10 rounded-xl bg-violet-500/15 border border-violet-500/25 flex items-center justify-center shrink-0">
                  <Wallet className="h-5 w-5 text-violet-400" />
                </div>
                <div className="flex-1">
                  <p className="text-sm font-bold text-white">Got spare cash sitting idle?</p>
                  <p className="text-[11px] text-slate-300">Tell us how much floating money you have and your time horizon — we&apos;ll build a precision recovery plan.</p>
                </div>
                <button
                  onClick={() => setShowAdvisor(true)}
                  className="flex items-center gap-2 px-4 py-2 bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white text-xs font-bold rounded-xl transition-all cursor-pointer shadow-lg shadow-violet-500/20 shrink-0"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Get Plan
                </button>
              </div>
            )}

            {/* Recovery Advisor */}
            <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 overflow-hidden">
              <div className="flex items-center justify-between px-4 py-3 border-b border-amber-500/10">
                <div className="flex items-center gap-2">
                  <Lightbulb className="h-4 w-4 text-amber-400" />
                  <p className="text-sm font-bold text-white">Recovery Advisor</p>
                  <span className="text-[9px] text-amber-400 bg-amber-500/10 border border-amber-500/20 px-2 py-0.5 rounded-full font-bold uppercase tracking-wider">AI</span>
                </div>
                <button
                  onClick={getAdvice}
                  disabled={advLoading}
                  className="flex items-center gap-1.5 px-3 py-1.5 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-black text-[11px] font-bold rounded-lg transition cursor-pointer"
                >
                  <Zap className={`h-3 w-3 ${advLoading ? 'animate-pulse' : ''}`} />
                  {advLoading ? 'Analysing…' : advice ? 'Refresh' : 'Get Advice'}
                </button>
              </div>

              {!advice && !advLoading && (
                <div className="px-4 py-8 text-center">
                  <Lightbulb className="h-8 w-8 mx-auto mb-2 text-amber-500/30" />
                  <p className="text-sm text-slate-300 mb-1">Smart recovery analysis for your portfolio</p>
                  <p className="text-[11px] text-slate-400">RSI signals · News sentiment · Averaging down calculator</p>
                </div>
              )}

              {advLoading && (
                <div className="px-4 py-8 text-center text-slate-500">
                  <div className="h-6 w-6 border-2 border-amber-500 border-t-transparent rounded-full animate-spin mx-auto mb-2" />
                  <p className="text-xs">Fetching signals and sentiment for each holding…</p>
                </div>
              )}

              {advice && !advLoading && (() => {
                const ps = advice.portfolio_summary;
                const sentColor = ps.sentiment_label === 'Positive' ? 'text-emerald-400' : ps.sentiment_label === 'Negative' ? 'text-rose-400' : 'text-amber-400';
                return (
                  <div className="p-4 space-y-4">
                    {/* Portfolio sentiment banner */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      {[{
                        label: 'In Loss', value: ps.in_loss, color: ps.in_loss > 0 ? 'text-rose-400' : 'text-slate-400',
                      }, {
                        label: 'In Profit', value: ps.in_profit, color: 'text-emerald-400',
                      }, {
                        label: 'Market Mood', value: ps.sentiment_label, color: sentColor,
                      }, {
                        label: 'Capital to Avg Down', value: fmtINR(ps.total_capital_to_avg_down), color: 'text-amber-400',
                      }].map(item => (
                        <div key={item.label} className="rounded-lg bg-white/[0.03] border border-white/[0.06] p-2.5 text-center">
                          <p className="text-[9px] text-slate-500 uppercase tracking-wider mb-0.5">{item.label}</p>
                          <p className={`text-sm font-bold ${item.color}`}>{item.value}</p>
                        </div>
                      ))}
                    </div>

                    {/* Per-holding cards */}
                    <div className="space-y-3">
                      {advice.insights.map(ins => {
                        const colors = {
                          emerald: { bg: 'bg-emerald-500/10', border: 'border-emerald-500/20', text: 'text-emerald-400', badge: 'bg-emerald-500/20' },
                          rose:    { bg: 'bg-rose-500/10',    border: 'border-rose-500/20',    text: 'text-rose-400',    badge: 'bg-rose-500/20' },
                          amber:   { bg: 'bg-amber-500/10',   border: 'border-amber-500/20',   text: 'text-amber-400',   badge: 'bg-amber-500/20' },
                          indigo:  { bg: 'bg-indigo-500/10',  border: 'border-indigo-500/20',  text: 'text-indigo-400',  badge: 'bg-indigo-500/20' },
                        };
                        const c = colors[ins.rec_color] || colors.amber;
                        const short = ins.ticker.replace('.NS','').replace('.BO','');
                        return (
                          <div key={ins.ticker} className={`rounded-xl border ${c.border} ${c.bg} p-3`}>
                            <div className="flex items-start justify-between gap-3 mb-2">
                              <div className="flex items-center gap-2">
                                <div className="h-8 w-8 rounded-lg bg-white/[0.05] border border-white/[0.08] flex items-center justify-center shrink-0">
                                  <span className="text-[9px] font-black text-white">{short.slice(0,3)}</span>
                                </div>
                                <div>
                                  <p className="text-[12px] font-bold text-white">{short}</p>
                                  <div className="flex items-center gap-1.5 mt-0.5">
                                    <span className={`text-[10px] font-bold ${ins.pnl_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                                      {ins.pnl_pct >= 0 ? '+' : ''}{fmt(ins.pnl_pct)}%
                                    </span>
                                    {ins.rsi != null && (
                                      <span className="text-[9px] text-slate-400">· RSI {ins.rsi}</span>
                                    )}
                                    <span className={`text-[9px] ${
                                      ins.signal === 'OVERSOLD' ? 'text-emerald-400' :
                                      ins.signal === 'OVERBOUGHT' ? 'text-rose-400' : 'text-slate-400'
                                    }`}>
                                      · {ins.signal}
                                    </span>
                                  </div>
                                </div>
                              </div>
                              <span className={`shrink-0 text-[10px] font-bold px-2.5 py-1 rounded-full ${c.badge} ${c.text} border ${c.border}`}>
                                {ins.rec_label}
                              </span>
                            </div>

                            <p className="text-[10px] text-slate-200 leading-relaxed mb-2">{ins.rec_reason}</p>

                            {/* Metrics row */}
                            <div className="flex flex-wrap gap-2">
                              <div className="flex items-center gap-1 text-[9px] text-slate-405">
                                <Target className="h-3 w-3" />
                                Sentiment: <span className={`font-bold ml-0.5 ${
                                  ins.news_sentiment > 0.1 ? 'text-emerald-400' :
                                  ins.news_sentiment < -0.1 ? 'text-rose-400' : 'text-slate-400'
                                }`}>{ins.news_sentiment > 0 ? '+' : ''}{ins.news_sentiment}</span>
                              </div>
                              {ins.in_loss && (
                                <div className="flex items-center gap-1 text-[9px] text-slate-405">
                                  <ArrowDownRight className="h-3 w-3" />
                                  Need <span className="font-bold text-rose-400 ml-0.5">+{fmt(ins.gain_to_breakeven_pct)}%</span> to break even
                                </div>
                              )}
                            </div>

                            {/* Avg down box */}
                            {ins.avg_down && (
                              <div className="mt-2.5 p-2.5 rounded-lg bg-white/[0.04] border border-white/[0.06]">
                                <p className="text-[9px] text-slate-300 font-bold uppercase tracking-wider mb-1.5">Averaging Down Calculator</p>
                                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
                                  {[{
                                    label: 'Add Qty', value: ins.avg_down.add_qty,
                                  }, {
                                    label: 'Capital Needed', value: fmtINR(ins.avg_down.add_cost),
                                  }, {
                                    label: 'New Avg Cost', value: ins.avg_down.new_avg_price != null ? `₹${ins.avg_down.new_avg_price.toLocaleString('en-IN')}` : '—',
                                  }, {
                                    label: 'Need to Break Even', value: `+${fmt(ins.avg_down.new_gain_to_breakeven_pct)}%`,
                                  }].map(m => (
                                    <div key={m.label} className="rounded bg-white/[0.03] p-1.5">
                                      <p className="text-[8px] text-slate-400 mb-0.5">{m.label}</p>
                                      <p className="text-[10px] font-bold text-white">{m.value}</p>
                                    </div>
                                  ))}
                                </div>
                                <p className="text-[9px] text-slate-400 mt-1.5">
                                  Buying {ins.avg_down.add_qty} more shares reduces your avg cost by <span className="text-amber-400 font-bold">{ins.avg_down.avg_cost_reduction_pct}%</span>
                                </p>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>

                    <p className="text-[9px] text-slate-700 text-center">Not financial advice. For educational purposes only.</p>
                  </div>
                );
              })()}
            </div>
            </>
            )}

            {/* Portfolio X-Ray & Dividends Tab */}
            {activeTab === 'xray' && (
              <PortfolioXRayAnalytics
                fundamentalsXray={result?.fundamentals_xray || intelDesk?.fundamentals_xray}
                fundamentals={result?.fundamentals_xray || intelDesk?.fundamentals_xray}
                dividendStream={result?.dividend_stream || intelDesk?.dividend_stream}
                benchmarkComparison={result?.benchmark_comparison || intelDesk?.benchmark_comparison}
                benchmark={result?.benchmark_comparison || intelDesk?.benchmark_comparison}
                holdings={result?.holdings || []}
                currencySymbol={s?.currency_symbol || '₹'}
                onApplyDriftRebalance={applyRebalance}
                onRebalance={applyRebalance}
              />
            )}

            {/* Capital Defense & Loss Desk Tab */}
            {activeTab === 'loss_desk' && (
              <PortfolioLossRecoveryDesk
                remediations={intelDesk?.loss_remediation}
                loading={intelLoading}
                currencySymbol={s?.currency_symbol || '₹'}
                onRefresh={() => fetchIntelligenceDesk()}
              />
            )}

            {/* Alpha Harvest & Profit Desk Tab */}
            {activeTab === 'profit_desk' && (
              <PortfolioProfitDesk
                alphaHarvests={intelDesk?.alpha_harvest}
                loading={intelLoading}
                currencySymbol={s?.currency_symbol || '₹'}
                onRefresh={() => fetchIntelligenceDesk()}
              />
            )}

            {/* Macro Stress Lab Tab */}
            {activeTab === 'stress_lab' && (
              <PortfolioStressLab
                macroStress={intelDesk?.macro_stress_lab}
                concentration={intelDesk?.concentration_audit}
                cashDeployer={intelDesk?.market_cash_deployer}
                loading={intelLoading}
                currencySymbol={s?.currency_symbol || '₹'}
                onRefresh={() => fetchIntelligenceDesk()}
              />
            )}

            {/* Portfolio Optimizer Tab */}
            {activeTab === 'optimizer' && result.holdings.length >= 2 && (
              <div className="space-y-4">
                <PortfolioOptimizer
                  optResult={optResult}
                  loading={optLoading}
                  error={optError}
                  onRebalance={applyRebalance}
                />
              </div>
            )}

            {/* Monte Carlo Wealth Engine Tab */}
            {activeTab === 'monte_carlo' && (
              <PortfolioMonteCarloWealth
                totalValue={result?.summary?.total_value || s.total_value}
                portfolioRisk={result?.risk || {}}
                holdings={result?.holdings || []}
                currencySymbol={s?.currency_symbol || '₹'}
              />
            )}

            {/* Capital Gains & Tax Optimizer Tab */}
            {activeTab === 'tax_desk' && (
              <PortfolioTaxDesk
                holdings={result?.holdings || []}
                totalValue={result?.summary?.total_value || s.total_value}
                totalCost={result?.summary?.total_cost || s.total_cost}
                currencySymbol={s?.currency_symbol || '₹'}
              />
            )}

            {/* As of */}
            <p className="text-[10px] text-slate-700 text-center">
              Last updated: {new Date(result.as_of).toLocaleString('en-IN')} · Data ~15 min delayed · Not financial advice
            </p>
          </>
        )}
      </div>
    </div>

    {/* Smart Capital Advisor Modal */}
    {showAdvisor && (
      <SmartCapitalAdvisor
        holdings={validRows}
        onClose={() => setShowAdvisor(false)}
      />
    )}
    </>
  );
}
