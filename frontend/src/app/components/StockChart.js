'use client';

import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  ComposedChart,
  Bar,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
  Cell
} from 'recharts';
import { 
  RefreshCw, 
  AlertTriangle, 
  Download, 
  SlidersHorizontal,
  ChevronDown, 
  ChevronUp, 
  Eye, 
  EyeOff,
  Layers,
  BarChart3
} from 'lucide-react';
import InfoBadge from './InfoBadge';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || (typeof window !== 'undefined' && (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1') ? 'http://localhost:8000' : 'https://stock-analysis-backend-seven.vercel.app');

function formatVol(volume, isUS = false) {
  if (volume === null || volume === undefined || isNaN(volume)) return '--';
  const v = Number(volume);
  if (isUS) {
    if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
    return v.toLocaleString();
  }
  if (v >= 1e7) return `${(v / 1e7).toFixed(2)} Cr`;
  if (v >= 1e5) return `${(v / 1e5).toFixed(2)} L`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)} K`;
  return v.toLocaleString();
}

const CustomTooltip = ({ active, payload, label, currSym }) => {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="bg-[#0f172a]/95 border border-slate-700/80 rounded-xl p-3 text-xs shadow-2xl backdrop-blur-md min-w-[190px]">
      <p className="text-slate-400 font-semibold mb-2 border-b border-slate-800 pb-1 flex items-center justify-between">
        <span>{label}</span>
        <span className="text-[10px] text-slate-500 font-mono">OHLCV</span>
      </p>
      <div className="space-y-1">
        {payload.map((p) => {
          if (p.value === null || p.value === undefined) return null;
          const isPriceKey = ['close', 'open', 'high', 'low', 'ma20', 'ma50', 'ma100', 'ma200', 'upperBand', 'lowerBand'].includes(p.dataKey);
          const isVolume = p.dataKey === 'volume' || p.dataKey === 'volumeMa20';
          const formattedVal = isVolume
            ? formatVol(p.value)
            : isPriceKey
            ? `${currSym || '₹'}${typeof p.value === 'number' ? p.value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : p.value}`
            : typeof p.value === 'number'
            ? p.value.toLocaleString(undefined, { maximumFractionDigits: 2 })
            : p.value;

          return (
            <div key={p.dataKey} className="flex items-center justify-between gap-3 py-0.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span 
                  className="w-2 h-2 rounded-full shrink-0" 
                  style={{ background: p.color || (p.dataKey === 'volume' ? '#14b8a6' : '#94a3b8') }} 
                />
                <span className="text-slate-400 truncate text-[11px]">{p.name}:</span>
              </div>
              <span className="text-white font-mono font-medium text-[11px] shrink-0">
                {formattedVal}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

// Wrapper that only renders children once it has real dimensions, passing them via render-prop
function ChartContainer({ height = 280, children }) {
  const ref = useRef(null);
  const [dimensions, setDimensions] = useState({ width: 0, height });

  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 10) {
          setDimensions({
            width: entry.contentRect.width,
            height: entry.contentRect.height || height
          });
        }
      }
    });
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [height]);

  return (
    <div ref={ref} className="w-full" style={{ height, minHeight: height }}>
      {dimensions.width > 0 ? children(dimensions.width, dimensions.height) : null}
    </div>
  );
}

export default function StockChart({ ticker }) {
  const [mounted, setMounted] = useState(false);
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [companyName, setCompanyName] = useState('');
  const [activeTimeframe, setActiveTimeframe] = useState('1Y');
  const [hoveredData, setHoveredData] = useState(null);

  // ── Overlay visibility controls ──
  const [showPrice, setShowPrice] = useState(true);
  const [priceChartStyle, setPriceChartStyle] = useState('area'); // 'area' | 'line'
  const [showVolumeOnMain, setShowVolumeOnMain] = useState(true);
  const [showMa20, setShowMa20] = useState(false);
  const [showMa50, setShowMa50] = useState(false);
  const [showMa100, setShowMa100] = useState(false);
  const [showMa200, setShowMa200] = useState(false);
  const [showBollinger, setShowBollinger] = useState(false);

  // ── Sub-Charts visibility controls ──
  const [showOscillatorsSection, setShowOscillatorsSection] = useState(true);
  const [showVolSubChart, setShowVolSubChart] = useState(true);
  const [showRsiSubChart, setShowRsiSubChart] = useState(true);
  const [showMacdSubChart, setShowMacdSubChart] = useState(true);
  const [showAdxSubChart, setShowAdxSubChart] = useState(true);

  // Active preset tracking
  const [activePreset, setActivePreset] = useState('clean'); // 'clean' | 'trend' | 'full' | 'custom'

  const isUS = ticker && !ticker.endsWith('.NS') && !ticker.endsWith('.BO');
  const currSym = isUS ? '$' : '₹';

  // Default dates for custom selection
  const [customStartDate, setCustomStartDate] = useState(() => {
    const today = new Date();
    const oneYearAgo = new Date(today.getFullYear() - 1, today.getMonth(), today.getDate());
    return oneYearAgo.toISOString().split('T')[0];
  });
  const [customEndDate, setCustomEndDate] = useState(() => {
    return new Date().toISOString().split('T')[0];
  });

  useEffect(() => { setMounted(true); }, []);

  useEffect(() => {
    if (!ticker) return;
    const fetchChart = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${API_BASE_URL}/api/analyze?ticker=${encodeURIComponent(ticker)}`);
        const json = await res.json();
        if (!res.ok) throw new Error(json.detail || 'Failed to fetch chart data');
        setData(json.chartData || []);
        setCompanyName(json.fundamentals?.name || ticker);
      } catch (err) {
        setError(err.message);
        setData([]);
      } finally {
        setLoading(false);
      }
    };
    fetchChart();
  }, [ticker]);

  // Apply Presets
  const applyPreset = (preset) => {
    setActivePreset(preset);
    if (preset === 'clean') {
      setShowPrice(true);
      setPriceChartStyle('area');
      setShowVolumeOnMain(true);
      setShowMa20(false);
      setShowMa50(false);
      setShowMa100(false);
      setShowMa200(false);
      setShowBollinger(false);
    } else if (preset === 'trend') {
      setShowPrice(true);
      setPriceChartStyle('line');
      setShowVolumeOnMain(true);
      setShowMa20(true);
      setShowMa50(true);
      setShowMa100(false);
      setShowMa200(true);
      setShowBollinger(false);
    } else if (preset === 'full') {
      setShowPrice(true);
      setPriceChartStyle('line');
      setShowVolumeOnMain(true);
      setShowMa20(true);
      setShowMa50(true);
      setShowMa100(true);
      setShowMa200(true);
      setShowBollinger(true);
    }
  };

  const toggleOverlay = (setter, currentValue) => {
    setter(!currentValue);
    setActivePreset('custom');
  };

  // Slices data based on active timeframe or custom dates
  const filteredData = useMemo(() => {
    if (!data || data.length === 0) return [];
    const sorted = [...data].sort((a, b) => new Date(a.date) - new Date(b.date));
    
    if (activeTimeframe === '5Y') {
      return sorted;
    }
    
    if (activeTimeframe === 'Custom') {
      const start = new Date(customStartDate);
      const end = new Date(customEndDate);
      return sorted.filter((d) => {
        const date = new Date(d.date);
        return date >= start && date <= end;
      });
    }
    
    const latestDateStr = sorted[sorted.length - 1].date;
    const latestDate = new Date(latestDateStr);
    let startDate = new Date(latestDate);
    
    if (activeTimeframe === '1D') {
      startDate.setDate(latestDate.getDate() - 5);
    } else if (activeTimeframe === '1W') {
      startDate.setDate(latestDate.getDate() - 7);
    } else if (activeTimeframe === '1M') {
      startDate.setMonth(latestDate.getMonth() - 1);
    } else if (activeTimeframe === '3M') {
      startDate.setMonth(latestDate.getMonth() - 3);
    } else if (activeTimeframe === '6M') {
      startDate.setMonth(latestDate.getMonth() - 6);
    } else if (activeTimeframe === '1Y') {
      startDate.setFullYear(latestDate.getFullYear() - 1);
    }
    
    return sorted.filter((d) => new Date(d.date) >= startDate);
  }, [data, activeTimeframe, customStartDate, customEndDate]);

  // Max volume in filtered window for secondary Y-axis scaling (bottom 25% of chart)
  const maxFilteredVol = useMemo(() => {
    if (!filteredData.length) return 1;
    return Math.max(...filteredData.map(d => d.volume || 0), 1);
  }, [filteredData]);

  // Average volume for colour coding
  const avgVol = useMemo(() => {
    return filteredData.length > 0
      ? filteredData.reduce((s, d) => s + (d.volume || 0), 0) / filteredData.length
      : 0;
  }, [filteredData]);

  if (!mounted) return null;

  if (loading) {
    return (
      <div className="h-96 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <div className="flex items-center gap-2 text-slate-400">
          <RefreshCw className="h-5 w-5 animate-spin" />
          <span className="text-sm">Loading chart data...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-32 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <div className="flex items-center gap-2 text-rose-400 text-sm">
          <AlertTriangle className="h-5 w-5" />
          <span>{error}</span>
        </div>
      </div>
    );
  }

  if (!data || data.length === 0) {
    return (
      <div className="h-32 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <span className="text-slate-400 text-sm">No chart data available</span>
      </div>
    );
  }

  const latestIndex = filteredData.length - 1;
  const activePoint = hoveredData || filteredData[latestIndex] || {};
  const prevPoint = hoveredData
    ? filteredData[Math.max(0, filteredData.findIndex(d => d.date === hoveredData.date) - 1)]
    : filteredData[Math.max(0, latestIndex - 1)];

  // Mathematical validation for OHLC
  const currentClose = activePoint.close !== undefined ? activePoint.close : '--';
  const currentOpen  = activePoint.open  !== undefined ? activePoint.open  : currentClose;
  const rawHigh      = activePoint.high  !== undefined ? activePoint.high  : currentClose;
  const rawLow       = activePoint.low   !== undefined ? activePoint.low   : currentClose;
  
  // Enforce mathematical truth in UI: High >= max(Open, Close), Low <= min(Open, Close)
  const currentHigh  = typeof rawHigh === 'number' && typeof currentOpen === 'number' && typeof currentClose === 'number'
    ? Math.max(rawHigh, currentOpen, currentClose)
    : rawHigh;
  const currentLow   = typeof rawLow === 'number' && typeof currentOpen === 'number' && typeof currentClose === 'number'
    ? Math.min(rawLow, currentOpen, currentClose)
    : rawLow;

  const currentVol = activePoint.volume !== undefined ? activePoint.volume : '--';

  // Calculate day change relative to previous bar
  let sessionDiff = null;
  let sessionPct = null;
  if (typeof currentClose === 'number' && prevPoint && typeof prevPoint.close === 'number' && prevPoint.close > 0) {
    sessionDiff = currentClose - prevPoint.close;
    sessionPct = (sessionDiff / prevPoint.close) * 100;
  } else if (typeof currentClose === 'number' && typeof currentOpen === 'number' && currentOpen > 0) {
    sessionDiff = currentClose - currentOpen;
    sessionPct = (sessionDiff / currentOpen) * 100;
  }

  const isUpSession = sessionDiff !== null ? sessionDiff >= 0 : true;

  // Thin out x-axis labels — max 8 labels regardless of data length
  const tickInterval = Math.max(1, Math.floor(filteredData.length / 8));
  const xTicks = filteredData.filter((_, i) => i % tickInterval === 0).map(d => d.date);

  const handleExportChartCSV = () => {
    if (!filteredData || filteredData.length === 0) return;
    const cleanTicker = (ticker || 'stock').replace(/[^a-zA-Z0-9_-]/g, '_');
    const headers = [
      'Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Volume_MA20',
      'MA_20', 'MA_50', 'MA_100', 'MA_200', 'BB_Upper', 'BB_Lower',
      'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist', 'ADX', 'ATR', 'OBV'
    ];
    const rows = filteredData.map(d => [
      d.date || '',
      d.open ?? '',
      d.high ?? '',
      d.low ?? '',
      d.close ?? '',
      d.volume ?? '',
      d.volumeMa20 ?? '',
      d.ma20 ?? '',
      d.ma50 ?? '',
      d.ma100 ?? '',
      d.ma200 ?? '',
      d.upperBand ?? '',
      d.lowerBand ?? '',
      d.rsi ?? '',
      d.macd ?? '',
      d.macdSignal ?? '',
      d.macdHist ?? '',
      d.adx ?? '',
      d.atr ?? '',
      d.obv ?? ''
    ]);

    const csvContent = [
      headers.join(','),
      ...rows.map(r => r.join(','))
    ].join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `${cleanTicker}_technical_history_${activeTimeframe}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const axisProps = {
    stroke: '#334155',
    fontSize: 10,
    tickLine: false,
    tick: { fill: '#64748b' },
  };

  return (
    <div className="space-y-4 w-full">
      {/* Chart Header & Controls Card */}
      <div className="bg-slate-900/60 rounded-xl p-4 sm:p-5 border border-slate-800/80 shadow-lg space-y-4 backdrop-blur-sm">
        
        {/* Top Header Row */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base sm:text-lg font-bold text-white tracking-tight flex items-center gap-2">
                <span>Live {companyName || ticker.replace('.NS', '').replace('.BO', '')} Share Price Chart</span>
              </h2>
              <InfoBadge infoKey="candlestick_chart" />
            </div>

            {/* Mathematically Verified O H L C Vol Row */}
            <div className="flex flex-wrap items-center gap-2.5 sm:gap-4 mt-2.5 text-xs">
              {activePoint.date && (
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800/80 text-slate-300 border border-slate-700/50">
                  {activePoint.date}
                </span>
              )}
              <span className="text-slate-400">
                O <span className="font-semibold text-slate-100 font-mono ml-0.5">{currSym}{typeof currentOpen === 'number' ? currentOpen.toFixed(2) : currentOpen}</span>
              </span>
              <span className="text-slate-400">
                H <span className="font-semibold text-slate-100 font-mono ml-0.5">{currSym}{typeof currentHigh === 'number' ? currentHigh.toFixed(2) : currentHigh}</span>
              </span>
              <span className="text-slate-400">
                L <span className="font-semibold text-slate-100 font-mono ml-0.5">{currSym}{typeof currentLow === 'number' ? currentLow.toFixed(2) : currentLow}</span>
              </span>
              <span className="text-slate-400">
                C <span className={`font-semibold font-mono ml-0.5 ${isUpSession ? 'text-emerald-400' : 'text-rose-400'}`}>
                  {currSym}{typeof currentClose === 'number' ? currentClose.toFixed(2) : currentClose}
                </span>
              </span>
              {sessionDiff !== null && (
                <span className={`font-mono text-[11px] font-semibold px-1.5 py-0.5 rounded ${isUpSession ? 'bg-emerald-500/10 text-emerald-400' : 'bg-rose-500/10 text-rose-400'}`}>
                  {sessionDiff >= 0 ? '+' : ''}{sessionDiff.toFixed(2)} ({sessionPct >= 0 ? '+' : ''}{sessionPct.toFixed(2)}%)
                </span>
              )}
              <span className="text-slate-400 hidden sm:inline">
                VOL <span className="font-semibold text-slate-100 font-mono ml-0.5">{formatVol(currentVol, isUS)}</span>
              </span>
              {showMa200 && activePoint.ma200 !== undefined && activePoint.ma200 !== null && (
                <span className="text-amber-400/90 font-medium hidden md:inline">
                  200 DMA <span className="font-semibold text-amber-300 font-mono ml-0.5">{currSym}{activePoint.ma200.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
                </span>
              )}
            </div>
          </div>

          {/* Timeframe & Export Controls */}
          <div className="flex items-center gap-2 max-w-full overflow-x-auto no-scrollbar py-0.5">
            <div className="flex items-center bg-slate-800/80 rounded-lg p-0.5 border border-slate-700/60 gap-0.5 sm:gap-1 flex-shrink-0 shadow-inner">
              {['1D', '1W', '1M', '3M', '6M', '1Y', '5Y', 'Custom'].map((p) => (
                <button
                  key={p}
                  onClick={() => {
                    setActiveTimeframe(p);
                    setHoveredData(null);
                  }}
                  className={`px-2.5 py-1 text-[11px] font-semibold rounded-md transition cursor-pointer touch-manipulation flex-shrink-0 ${
                    activeTimeframe === p
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'text-slate-400 hover:text-white hover:bg-slate-700/50'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>

            <button
              onClick={handleExportChartCSV}
              title="Export historical OHLCV and technical indicator series to CSV"
              className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-slate-800/80 hover:bg-emerald-600/20 text-slate-300 hover:text-emerald-400 border border-slate-700/60 hover:border-emerald-500/30 transition-all cursor-pointer shadow-sm flex-shrink-0 touch-manipulation"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Export CSV</span>
            </button>
          </div>
        </div>

        {/* Custom Range Picker inputs */}
        {activeTimeframe === 'Custom' && (
          <div className="flex flex-wrap items-center gap-3 p-3 bg-slate-800/40 rounded-lg border border-slate-700/50 animate-fadeIn">
            <div className="flex items-center gap-2">
              <span className="text-[10px] text-slate-400 font-bold uppercase">START DATE</span>
              <input
                type="date"
                value={customStartDate}
                onChange={(e) => {
                  setCustomStartDate(e.target.value);
                  setHoveredData(null);
                }}
                className="bg-slate-900 border border-slate-700 text-white rounded px-2.5 py-1 text-xs focus:outline-none focus:border-blue-500"
              />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] text-slate-400 font-bold uppercase">END DATE</span>
              <input
                type="date"
                value={customEndDate}
                onChange={(e) => {
                  setCustomEndDate(e.target.value);
                  setHoveredData(null);
                }}
                className="bg-slate-900 border border-slate-700 text-white rounded px-2.5 py-1 text-xs focus:outline-none focus:border-blue-500"
              />
            </div>
          </div>
        )}

        {/* ── INTERACTIVE OPTIONS BAR: View Presets & Custom Overlays Selector ── */}
        <div className="pt-2 border-t border-slate-800/80 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            
            {/* Quick View Presets */}
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider flex items-center gap-1">
                <SlidersHorizontal className="w-3 h-3 text-slate-400" />
                <span>View Preset:</span>
              </span>
              <div className="flex items-center bg-slate-800/70 rounded-lg p-0.5 border border-slate-700/60 gap-1">
                <button
                  onClick={() => applyPreset('clean')}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition flex items-center gap-1 cursor-pointer ${
                    activePreset === 'clean'
                      ? 'bg-emerald-500/20 text-emerald-300 font-semibold border border-emerald-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Just clean Price and Volume, no indicator clutter"
                >
                  <span>🎯 Clean Price</span>
                </button>
                <button
                  onClick={() => applyPreset('trend')}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition flex items-center gap-1 cursor-pointer ${
                    activePreset === 'trend'
                      ? 'bg-blue-500/20 text-blue-300 font-semibold border border-blue-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Price, Volume, and key 20/50/200 DMAs"
                >
                  <span>📈 Core Trend</span>
                </button>
                <button
                  onClick={() => applyPreset('full')}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition flex items-center gap-1 cursor-pointer ${
                    activePreset === 'full'
                      ? 'bg-purple-500/20 text-purple-300 font-semibold border border-purple-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="All Moving Averages and Bollinger Bands"
                >
                  <span>⚡ All Indicators</span>
                </button>
              </div>
            </div>

            {/* Price Style toggle */}
            <div className="flex items-center gap-1 text-[11px] bg-slate-800/50 px-2 py-0.5 rounded-lg border border-slate-700/50">
              <span className="text-slate-400 text-[10px] uppercase font-bold mr-1">Style:</span>
              <button
                onClick={() => setPriceChartStyle('area')}
                className={`px-2 py-0.5 rounded cursor-pointer transition ${priceChartStyle === 'area' ? 'bg-emerald-500/20 text-emerald-300 font-semibold' : 'text-slate-400 hover:text-slate-200'}`}
              >
                Area Fill
              </button>
              <button
                onClick={() => setPriceChartStyle('line')}
                className={`px-2 py-0.5 rounded cursor-pointer transition ${priceChartStyle === 'line' ? 'bg-emerald-500/20 text-emerald-300 font-semibold' : 'text-slate-400 hover:text-slate-200'}`}
              >
                Pure Line
              </button>
            </div>
          </div>

          {/* Individual Overlay Pills (Multi-Select) */}
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <span className="text-[10px] text-slate-400 uppercase font-bold mr-1 flex items-center gap-1">
              <Layers className="w-3 h-3 text-slate-400" />
              <span>Overlays:</span>
            </span>

            {/* Price Toggle */}
            <button
              onClick={() => toggleOverlay(setShowPrice, showPrice)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showPrice
                  ? 'bg-emerald-950/40 text-emerald-300 border-emerald-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <span>Price</span>
              {showPrice ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* Main Volume Overlay Toggle */}
            <button
              onClick={() => toggleOverlay(setShowVolumeOnMain, showVolumeOnMain)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showVolumeOnMain
                  ? 'bg-slate-800 text-teal-300 border-teal-500/50 shadow-sm'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
              title="Show volume histogram bars directly at the base of the price chart"
            >
              <BarChart3 className="w-2.5 h-2.5 text-teal-400" />
              <span>Volume on Chart</span>
              {showVolumeOnMain ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* MA 20 */}
            <button
              onClick={() => toggleOverlay(setShowMa20, showMa20)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showMa20
                  ? 'bg-blue-950/40 text-blue-300 border-blue-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-blue-500" />
              <span>MA 20</span>
              {showMa20 ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* MA 50 */}
            <button
              onClick={() => toggleOverlay(setShowMa50, showMa50)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showMa50
                  ? 'bg-orange-950/40 text-orange-300 border-orange-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-orange-500" />
              <span>MA 50</span>
              {showMa50 ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* MA 100 */}
            <button
              onClick={() => toggleOverlay(setShowMa100, showMa100)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showMa100
                  ? 'bg-purple-950/40 text-purple-300 border-purple-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-purple-500" />
              <span>MA 100</span>
              {showMa100 ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* MA 200 */}
            <button
              onClick={() => toggleOverlay(setShowMa200, showMa200)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showMa200
                  ? 'bg-amber-950/40 text-amber-300 border-amber-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              <span>MA 200 (Golden/Death)</span>
              {showMa200 ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>

            {/* Bollinger Bands */}
            <button
              onClick={() => toggleOverlay(setShowBollinger, showBollinger)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                showBollinger
                  ? 'bg-sky-950/40 text-sky-300 border-sky-500/50'
                  : 'bg-slate-800/40 text-slate-500 border-slate-700/30 hover:text-slate-300'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-sky-400" />
              <span>Bollinger Bands</span>
              {showBollinger ? <Eye className="w-2.5 h-2.5 opacity-70" /> : <EyeOff className="w-2.5 h-2.5 opacity-40" />}
            </button>
          </div>
        </div>

        {/* ── Main Chart Canvas ── */}
        <div className="bg-slate-950/70 rounded-xl p-3 border border-slate-800/90 shadow-inner">
          <ChartContainer height={300}>
            {(width, height) => (
              <ComposedChart 
                width={width}
                height={height}
                data={filteredData} 
                margin={{ top: 10, right: 12, left: -10, bottom: 0 }}
                onMouseMove={(e) => {
                  if (e && e.activePayload && e.activePayload.length > 0) {
                    setHoveredData(e.activePayload[0].payload);
                  }
                }}
                onMouseLeave={() => setHoveredData(null)}
              >
                <defs>
                  <linearGradient id="priceAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0.0} />
                  </linearGradient>
                </defs>

                <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                
                {/* Primary Price Axis */}
                <YAxis
                  yAxisId="price"
                  domain={['auto', 'auto']}
                  {...axisProps}
                  tickFormatter={(v) => `${currSym}${v.toLocaleString(undefined, { maximumFractionDigits: 1 })}`}
                  width={68}
                />

                {/* Secondary Volume Axis scaled to stay at the bottom 25% of the chart */}
                <YAxis
                  yAxisId="volume"
                  orientation="right"
                  domain={[0, maxFilteredVol * 4]}
                  hide
                />

                <Tooltip content={<CustomTooltip currSym={currSym} />} />

                {/* 1. Main Chart Volume Overlay (if active) */}
                {showVolumeOnMain && (
                  <Bar
                    yAxisId="volume"
                    dataKey="volume"
                    name="Volume"
                    maxBarSize={6}
                    opacity={0.35}
                  >
                    {filteredData.map((entry, i) => {
                      const isUp = entry.open != null
                        ? entry.close >= entry.open
                        : (i > 0 && filteredData[i - 1] ? entry.close >= filteredData[i - 1].close : true);
                      return (
                        <Cell
                          key={`mv-${i}`}
                          fill={isUp ? '#10b981' : '#ef4444'}
                        />
                      );
                    })}
                  </Bar>
                )}

                {/* 2. Bollinger Bands (if active) */}
                {showBollinger && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="upperBand" 
                    stroke="#38bdf8" 
                    strokeWidth={1} 
                    strokeDasharray="3 3" 
                    dot={false} 
                    name="BB Upper" 
                  />
                )}
                {showBollinger && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="lowerBand" 
                    stroke="#38bdf8" 
                    strokeWidth={1} 
                    strokeDasharray="3 3" 
                    dot={false} 
                    name="BB Lower" 
                  />
                )}

                {/* 3. Price Series (Area vs Pure Line) */}
                {showPrice && priceChartStyle === 'area' && (
                  <Area
                    yAxisId="price"
                    type="monotone"
                    dataKey="close"
                    stroke="#10b981"
                    strokeWidth={2}
                    fillOpacity={1}
                    fill="url(#priceAreaGrad)"
                    dot={false}
                    name="Price (Close)"
                  />
                )}
                {showPrice && priceChartStyle === 'line' && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="close"  
                    stroke="#10b981" 
                    strokeWidth={2}   
                    dot={false} 
                    name="Price (Close)" 
                  />
                )}

                {/* 4. Moving Averages (if active) */}
                {showMa20 && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="ma20"   
                    stroke="#3b82f6" 
                    strokeWidth={1.2} 
                    dot={false} 
                    name="MA 20" 
                  />
                )}
                {showMa50 && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="ma50"   
                    stroke="#f97316" 
                    strokeWidth={1.2} 
                    dot={false} 
                    name="MA 50" 
                  />
                )}
                {showMa100 && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="ma100"  
                    stroke="#8b5cf6" 
                    strokeWidth={1.2} 
                    dot={false} 
                    name="MA 100" 
                  />
                )}
                {showMa200 && (
                  <Line 
                    yAxisId="price" 
                    type="monotone" 
                    dataKey="ma200"  
                    stroke="#eab308" 
                    strokeWidth={1.4} 
                    strokeDasharray="3 3" 
                    dot={false} 
                    name="MA 200 (Golden/Death Cross)" 
                  />
                )}
              </ComposedChart>
            )}
          </ChartContainer>
        </div>
      </div>

      {/* ── SUB-CHARTS PANEL SELECTOR BAR ── */}
      <div className="bg-slate-900/40 rounded-xl p-3 border border-slate-800/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowOscillatorsSection(!showOscillatorsSection)}
            className="flex items-center gap-1.5 text-xs font-semibold text-slate-300 hover:text-white transition cursor-pointer"
          >
            {showOscillatorsSection ? <ChevronUp className="w-3.5 h-3.5 text-blue-400" /> : <ChevronDown className="w-3.5 h-3.5 text-blue-400" />}
            <span>Technical Oscillators & Sub-Panels</span>
          </button>
          <span className="text-[10px] text-slate-500 font-medium">
            ({[showVolSubChart, showRsiSubChart, showMacdSubChart, showAdxSubChart].filter(Boolean).length}/4 visible)
          </span>
        </div>

        {/* Quick toggles for individual sub-charts */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => {
              const allOn = showVolSubChart && showRsiSubChart && showMacdSubChart && showAdxSubChart;
              setShowVolSubChart(!allOn);
              setShowRsiSubChart(!allOn);
              setShowMacdSubChart(!allOn);
              setShowAdxSubChart(!allOn);
              if (!allOn) setShowOscillatorsSection(true);
            }}
            className="px-2 py-0.5 rounded text-[10px] font-semibold bg-slate-800 hover:bg-slate-700 text-slate-300 transition cursor-pointer border border-slate-700/60"
          >
            {showVolSubChart && showRsiSubChart && showMacdSubChart && showAdxSubChart ? 'Hide All' : 'Show All'}
          </button>

          <button
            onClick={() => { setShowVolSubChart(!showVolSubChart); setShowOscillatorsSection(true); }}
            className={`px-2 py-0.5 rounded text-[10px] font-semibold transition cursor-pointer border ${showVolSubChart ? 'bg-teal-500/20 text-teal-300 border-teal-500/40' : 'bg-slate-800/40 text-slate-500 border-slate-700/40'}`}
          >
            Volume Panel
          </button>

          <button
            onClick={() => { setShowRsiSubChart(!showRsiSubChart); setShowOscillatorsSection(true); }}
            className={`px-2 py-0.5 rounded text-[10px] font-semibold transition cursor-pointer border ${showRsiSubChart ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40' : 'bg-slate-800/40 text-slate-500 border-slate-700/40'}`}
          >
            RSI (14)
          </button>

          <button
            onClick={() => { setShowMacdSubChart(!showMacdSubChart); setShowOscillatorsSection(true); }}
            className={`px-2 py-0.5 rounded text-[10px] font-semibold transition cursor-pointer border ${showMacdSubChart ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' : 'bg-slate-800/40 text-slate-500 border-slate-700/40'}`}
          >
            MACD
          </button>

          <button
            onClick={() => { setShowAdxSubChart(!showAdxSubChart); setShowOscillatorsSection(true); }}
            className={`px-2 py-0.5 rounded text-[10px] font-semibold transition cursor-pointer border ${showAdxSubChart ? 'bg-purple-500/20 text-purple-300 border-purple-500/40' : 'bg-slate-800/40 text-slate-500 border-slate-700/40'}`}
          >
            ADX Trend
          </button>
        </div>
      </div>

      {/* ── Sub-Charts Accordion Section ── */}
      {showOscillatorsSection && (
        <div className="space-y-4 animate-fadeIn">
          
          {/* Sub-Panel 1: Dedicated Volume */}
          {showVolSubChart && (
            <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
              <div className="flex items-center justify-between mb-1">
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-slate-300">Volume</h3>
                  <InfoBadge infoKey="volume" />
                  <span className="text-slate-400 font-normal ml-2 text-xs">
                    green = above avg · red = below avg
                  </span>
                </div>
                <button
                  onClick={() => setShowVolSubChart(false)}
                  className="text-slate-400 hover:text-slate-300 text-xs cursor-pointer"
                  title="Hide Volume sub-chart"
                >
                  ✕
                </button>
              </div>
              <ChartContainer height={128}>
                {(width, height) => (
                  <ComposedChart 
                    width={width}
                    height={height}
                    data={filteredData} 
                    margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                    onMouseMove={(e) => {
                      if (e && e.activePayload && e.activePayload.length > 0) {
                        setHoveredData(e.activePayload[0].payload);
                      }
                    }}
                    onMouseLeave={() => setHoveredData(null)}
                  >
                    <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                    <YAxis {...axisProps} tickFormatter={(v) => formatVol(v, isUS)} width={60} />
                    <Tooltip content={<CustomTooltip currSym={currSym} />} />
                    <Bar dataKey="volume" name="Volume" maxBarSize={6} radius={[2, 2, 0, 0]}>
                      {filteredData.map((entry, i) => (
                        <Cell key={`v-${i}`} fill={entry.volume >= avgVol ? '#10b981' : '#ef4444'} opacity={0.7} />
                      ))}
                    </Bar>
                    <Line type="monotone" dataKey="volumeMa20" stroke="#facc15" strokeWidth={1.5} dot={false} name="Vol MA20" />
                  </ComposedChart>
                )}
              </ChartContainer>
            </div>
          )}

          {/* Sub-Panels 2 & 3: RSI + MACD Grid */}
          {(showRsiSubChart || showMacdSubChart) && (
            <div className={`grid grid-cols-1 ${showRsiSubChart && showMacdSubChart ? 'md:grid-cols-2' : 'grid-cols-1'} gap-4`} style={{ minWidth: 0 }}>
              
              {/* RSI (14) */}
              {showRsiSubChart && (
                <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-semibold text-slate-300">RSI (14)</h3>
                      <InfoBadge infoKey="rsi_indicator" />
                    </div>
                    <button
                      onClick={() => setShowRsiSubChart(false)}
                      className="text-slate-400 hover:text-slate-300 text-xs cursor-pointer"
                      title="Hide RSI sub-chart"
                    >
                      ✕
                    </button>
                  </div>
                  <ChartContainer height={160}>
                    {(width, height) => (
                      <ComposedChart 
                        width={width}
                        height={height}
                        data={filteredData} 
                        margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                        onMouseMove={(e) => {
                          if (e && e.activePayload && e.activePayload.length > 0) {
                            setHoveredData(e.activePayload[0].payload);
                          }
                        }}
                        onMouseLeave={() => setHoveredData(null)}
                      >
                        <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                        <YAxis domain={[0, 100]} {...axisProps} width={30} />
                        <Tooltip content={<CustomTooltip currSym={currSym} />} />
                        <ReferenceLine y={70} stroke="#ef4444" strokeDasharray="4 3"
                          label={{ value: '70', fill: '#ef4444', fontSize: 9, position: 'insideTopRight' }} />
                        <ReferenceLine y={30} stroke="#3b82f6" strokeDasharray="4 3"
                          label={{ value: '30', fill: '#3b82f6', fontSize: 9, position: 'insideBottomRight' }} />
                        <ReferenceLine y={50} stroke="#475569" strokeDasharray="2 4" />
                        <Line type="monotone" dataKey="rsi" stroke="#818cf8" strokeWidth={2} dot={false} name="RSI" />
                      </ComposedChart>
                    )}
                  </ChartContainer>
                </div>
              )}

              {/* MACD + Histogram */}
              {showMacdSubChart && (
                <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-semibold text-slate-300">MACD · Signal · Histogram</h3>
                      <InfoBadge infoKey="macd_indicator" />
                    </div>
                    <button
                      onClick={() => setShowMacdSubChart(false)}
                      className="text-slate-400 hover:text-slate-300 text-xs cursor-pointer"
                      title="Hide MACD sub-chart"
                    >
                      ✕
                    </button>
                  </div>
                  <ChartContainer height={160}>
                    {(width, height) => (
                      <ComposedChart 
                        width={width}
                        height={height}
                        data={filteredData} 
                        margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                        onMouseMove={(e) => {
                          if (e && e.activePayload && e.activePayload.length > 0) {
                            setHoveredData(e.activePayload[0].payload);
                          }
                        }}
                        onMouseLeave={() => setHoveredData(null)}
                      >
                        <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                        <YAxis {...axisProps} width={45} />
                        <Tooltip content={<CustomTooltip currSym={currSym} />} />
                        <ReferenceLine y={0} stroke="#475569" />
                        <Bar dataKey="macdHist" name="Histogram" maxBarSize={4} radius={[2, 2, 0, 0]}>
                          {filteredData.map((entry, i) => (
                            <Cell key={`h-${i}`} fill={entry.macdHist >= 0 ? '#10b981' : '#ef4444'} opacity={0.6} />
                          ))}
                        </Bar>
                        <Line type="monotone" dataKey="macd"       stroke="#f43f5e" strokeWidth={1.5} dot={false} name="MACD" />
                        <Line type="monotone" dataKey="macdSignal" stroke="#06b6d4" strokeWidth={1.5} dot={false} name="Signal" />
                      </ComposedChart>
                    )}
                  </ChartContainer>
                </div>
              )}
            </div>
          )}

          {/* Sub-Panel 4: ADX Trend Strength */}
          {showAdxSubChart && (
            <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-slate-300">
                    ADX — Trend Strength
                  </h3>
                  <InfoBadge infoKey="adx_indicator" />
                  <span className="text-slate-400 font-normal text-xs">
                    &lt;15 no trend · 15-25 developing · &gt;25 strong
                  </span>
                </div>
                <button
                  onClick={() => setShowAdxSubChart(false)}
                  className="text-slate-400 hover:text-slate-300 text-xs cursor-pointer"
                  title="Hide ADX sub-chart"
                >
                  ✕
                </button>
              </div>
              <ChartContainer height={128}>
                {(width, height) => (
                  <ComposedChart 
                    width={width}
                    height={height}
                    data={filteredData} 
                    margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                    onMouseMove={(e) => {
                      if (e && e.activePayload && e.activePayload.length > 0) {
                        setHoveredData(e.activePayload[0].payload);
                      }
                    }}
                    onMouseLeave={() => setHoveredData(null)}
                  >
                    <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                    <YAxis domain={[0, 60]} {...axisProps} width={30} />
                    <Tooltip content={<CustomTooltip currSym={currSym} />} />
                    <ReferenceLine y={25} stroke="#f97316" strokeDasharray="4 3"
                      label={{ value: '25', fill: '#f97316', fontSize: 9, position: 'insideTopRight' }} />
                    <ReferenceLine y={15} stroke="#64748b" strokeDasharray="4 3"
                      label={{ value: '15', fill: '#94a3b8', fontSize: 9, position: 'insideTopRight' }} />
                    <Line type="monotone" dataKey="adx" stroke="#a78bfa" strokeWidth={2} dot={false} name="ADX" />
                  </ComposedChart>
                )}
              </ChartContainer>
            </div>
          )}

        </div>
      )}
    </div>
  );
}
