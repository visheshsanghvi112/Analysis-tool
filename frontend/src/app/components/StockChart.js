'use client';

import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import {
  ComposedChart,
  Bar,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  Cell,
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
  BarChart3,
  CandlestickChart,
  TrendingUp,
  X,
} from 'lucide-react';
import InfoBadge from './InfoBadge';

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ||
  (typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://localhost:8000'
    : 'https://stock-analysis-backend-seven.vercel.app');

const TIMEFRAME_OPTIONS = [
  { id: '5D', label: '5D', hint: 'Last 5 trading sessions (daily OHLCV bars)' },
  { id: '1M', label: '1M', hint: 'Last 1 month (daily bars)' },
  { id: '3M', label: '3M', hint: 'Last 3 months (daily bars)' },
  { id: '6M', label: '6M', hint: 'Last 6 months (daily bars)' },
  { id: '1Y', label: '1Y', hint: 'Last 1 year (daily bars)' },
  { id: '3Y', label: '3Y', hint: 'Last 3 years (daily bars)' },
  { id: '5Y', label: '5Y', hint: 'Full loaded 5-year history (daily bars)' },
  { id: 'Custom', label: 'Custom', hint: 'Choose custom start and end dates' },
];

function formatVol(volume, isUS = false) {
  if (volume === null || volume === undefined || Number.isNaN(Number(volume))) return '--';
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

function formatPrice(val, currSym = '₹') {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '--';
  return `${currSym}${Number(val).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function shiftIsoDate(isoDate, { months = 0, years = 0 }) {
  const parts = String(isoDate || '').split('-').map(Number);
  if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
  const dt = new Date(Date.UTC(parts[0] - years, parts[1] - 1 - months, parts[2]));
  return dt.toISOString().split('T')[0];
}

/**
 * Roving-tabindex keyboard fallback for role="toolbar" when native focusgroup is unsupported.
 */
function useToolbarRovingFocus(toolbarRef, depsKey) {
  useEffect(() => {
    const bar = toolbarRef.current;
    if (!bar || 'focusGroup' in HTMLElement.prototype) return;

    const getItems = () =>
      Array.from(bar.querySelectorAll('button')).filter(
        (btn) => !btn.disabled && btn.getAttribute('aria-hidden') !== 'true'
      );

    const items = getItems();
    if (!items.length) return;

    const existingActive = items.find((btn) => btn.tabIndex === 0) || items[0];
    items.forEach((btn) => {
      btn.tabIndex = btn === existingActive ? 0 : -1;
    });

    const handleFocusIn = (e) => {
      const currentItems = getItems();
      const target = e.target.closest('button');
      if (!target || !currentItems.includes(target)) return;
      currentItems.forEach((btn) => {
        btn.tabIndex = btn === target ? 0 : -1;
      });
    };

    const handleKeyDown = (e) => {
      const currentItems = getItems();
      if (!currentItems.length) return;
      const activeIdx = currentItems.indexOf(document.activeElement);
      if (activeIdx === -1) return;

      const rtl = getComputedStyle(bar).direction === 'rtl';
      let nextIdx = null;
      if (e.key === 'ArrowRight') nextIdx = (activeIdx + (rtl ? -1 : 1) + currentItems.length) % currentItems.length;
      else if (e.key === 'ArrowLeft') nextIdx = (activeIdx + (rtl ? 1 : -1) + currentItems.length) % currentItems.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = currentItems.length - 1;

      if (nextIdx !== null) {
        e.preventDefault();
        const nextBtn = currentItems[nextIdx];
        currentItems.forEach((btn) => {
          btn.tabIndex = btn === nextBtn ? 0 : -1;
        });
        nextBtn.focus();
      }
    };

    bar.addEventListener('focusin', handleFocusIn);
    bar.addEventListener('keydown', handleKeyDown);
    return () => {
      bar.removeEventListener('focusin', handleFocusIn);
      bar.removeEventListener('keydown', handleKeyDown);
    };
  }, [toolbarRef, depsKey]);
}

/**
 * Custom SVG OHLC candlestick glyph for Recharts Bar with ranged [low, high] dataKey.
 */
function CandlestickShape({ x, y, width, height, payload }) {
  if (!payload || x == null || y == null || width == null || height == null) return null;
  const close = payload.close;
  const open = payload.open ?? close;
  const high = payload.high;
  const low = payload.low;
  if (close == null || open == null || high == null || low == null) return null;

  const isBull = close >= open;
  const color = isBull ? '#10b981' : '#f43f5e';
  const span = high - low;
  const centerX = x + width / 2;
  const bodyWidth = Math.max(2, Math.min(width * 0.72, 12));
  const bodyX = centerX - bodyWidth / 2;

  const openY = span > 0 ? y + ((high - open) / span) * height : y;
  const closeY = span > 0 ? y + ((high - close) / span) * height : y;
  const bodyTop = Math.min(openY, closeY);
  const bodyHeight = Math.max(1.5, Math.abs(closeY - openY));

  return (
    <g>
      <line x1={centerX} y1={y} x2={centerX} y2={y + height} stroke={color} strokeWidth={1.25} />
      <rect
        x={bodyX}
        y={bodyTop}
        width={bodyWidth}
        height={bodyHeight}
        fill={isBull ? '#10b981' : '#f43f5e'}
        fillOpacity={isBull ? 0.85 : 0.92}
        stroke={color}
        strokeWidth={1}
        rx={1}
      />
    </g>
  );
}

const CustomTooltip = ({ active, payload, label, currSym, isUS, includeOHLC = false }) => {
  if (!active || !payload || !payload.length) return null;
  const row = payload[0]?.payload;
  const filteredPayload = payload.filter(
    (p) =>
      p.value !== null &&
      p.value !== undefined &&
      p.dataKey !== 'candleRange' &&
      !(includeOHLC && p.dataKey === 'close')
  );

  const isUpCandle = row && row.open != null && row.close != null ? row.close >= row.open : true;

  return (
    <div className="bg-[#0f172a]/95 border border-slate-700/80 rounded-xl p-3 text-xs shadow-2xl backdrop-blur-md min-w-[205px]">
      <div className="text-slate-300 font-semibold mb-2 border-b border-slate-800 pb-1 flex items-center justify-between gap-2">
        <span className="font-mono">{label}</span>
        {includeOHLC && row?.volume !== undefined && (
          <span className="text-[10px] text-teal-300 font-mono">
            Vol {formatVol(row.volume, isUS)}
          </span>
        )}
      </div>

      {includeOHLC && row && row.close !== undefined && (
        <div className="grid grid-cols-2 gap-x-3 gap-y-1 mb-2 pb-1.5 border-b border-slate-800/80 font-mono text-[11px]">
          <div className="flex justify-between gap-1">
            <span className="text-slate-400">O</span>
            <span className="text-slate-200">{formatPrice(row.open, currSym)}</span>
          </div>
          <div className="flex justify-between gap-1">
            <span className="text-slate-400">H</span>
            <span className="text-slate-200">{formatPrice(row.high, currSym)}</span>
          </div>
          <div className="flex justify-between gap-1">
            <span className="text-slate-400">L</span>
            <span className="text-slate-200">{formatPrice(row.low, currSym)}</span>
          </div>
          <div className="flex justify-between gap-1">
            <span className="text-slate-400">C</span>
            <span className={isUpCandle ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
              {formatPrice(row.close, currSym)}
            </span>
          </div>
        </div>
      )}

      <div className="space-y-1">
        {filteredPayload.map((p) => {
          const isPriceKey = [
            'close',
            'open',
            'high',
            'low',
            'ma20',
            'ma50',
            'ma100',
            'ma200',
            'upperBand',
            'lowerBand',
          ].includes(p.dataKey);
          const isVolume = p.dataKey === 'volume' || p.dataKey === 'volumeMa20';
          const formattedVal = isVolume
            ? formatVol(p.value, isUS)
            : isPriceKey
            ? formatPrice(p.value, currSym)
            : typeof p.value === 'number'
            ? p.value.toLocaleString(undefined, { maximumFractionDigits: 2 })
            : p.value;

          const dotColor =
            p.dataKey === 'volume'
              ? isUpCandle
                ? '#10b981'
                : '#f43f5e'
              : p.color || '#94a3b8';

          return (
            <div key={p.dataKey} className="flex items-center justify-between gap-3 py-0.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="w-2 h-2 rounded-full shrink-0" style={{ background: dotColor }} />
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
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height) || height;
        if (w > 10) {
          setDimensions((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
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

const FOCUS_RING_CLS =
  'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-400';

export default function StockChart({ ticker }) {
  const [mounted, setMounted] = useState(false);
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [companyName, setCompanyName] = useState('');
  const [activeTimeframe, setActiveTimeframe] = useState('1Y');
  const [hoveredData, setHoveredData] = useState(null);
  const [statusMessage, setStatusMessage] = useState('');

  // ── User-Selectable Main Chart & Volume Controls ──
  const [showPrice, setShowPrice] = useState(true);
  const [priceChartStyle, setPriceChartStyle] = useState('area'); // 'area' | 'line' | 'candle'
  const [showVolumeUnderPrice, setShowVolumeUnderPrice] = useState(true);
  const [showVolMa20, setShowVolMa20] = useState(true);
  const [showMa20, setShowMa20] = useState(false);
  const [showMa50, setShowMa50] = useState(false);
  const [showMa100, setShowMa100] = useState(false);
  const [showMa200, setShowMa200] = useState(false);
  const [showBollinger, setShowBollinger] = useState(false);

  // ── Sub-Charts (Oscillators) visibility controls ──
  const [showOscillatorsSection, setShowOscillatorsSection] = useState(true);
  const [showRsiSubChart, setShowRsiSubChart] = useState(true);
  const [showMacdSubChart, setShowMacdSubChart] = useState(true);
  const [showAdxSubChart, setShowAdxSubChart] = useState(true);

  // Active preset tracking
  const [activePreset, setActivePreset] = useState('price_vol'); // 'clean' | 'price_vol' | 'trend' | 'full' | 'custom'

  const timeframeToolbarRef = useRef(null);
  const optionsToolbarRef = useRef(null);
  const oscillatorToolbarRef = useRef(null);

  const isUS = Boolean(ticker && !ticker.endsWith('.NS') && !ticker.endsWith('.BO') && !ticker.startsWith('^'));
  const currSym = isUS ? '$' : '₹';

  // Default dates for custom selection
  const [customStartDate, setCustomStartDate] = useState(() => {
    const today = new Date();
    const oneYearAgo = new Date(Date.UTC(today.getUTCFullYear() - 1, today.getUTCMonth(), today.getUTCDate()));
    return oneYearAgo.toISOString().split('T')[0];
  });
  const [customEndDate, setCustomEndDate] = useState(() => new Date().toISOString().split('T')[0]);

  useEffect(() => {
    setMounted(true);
  }, []);

  useEffect(() => {
    if (!ticker) return;
    let cancelled = false;
    const fetchChart = async () => {
      setLoading(true);
      setError(null);
      setHoveredData(null);
      try {
        const res = await fetch(`${API_BASE_URL}/api/analyze?ticker=${encodeURIComponent(ticker)}`);
        const json = await res.json();
        if (!res.ok) throw new Error(json.detail || 'Failed to fetch chart data');
        if (!cancelled) {
          setData(json.chartData || []);
          setCompanyName(json.fundamentals?.name || ticker);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message);
          setData([]);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    fetchChart();
    return () => {
      cancelled = true;
    };
  }, [ticker]);

  // Pre-normalize OHLC mathematically once on load so Chart, Candles, Header, and Tooltip agree 100%
  const normalizedData = useMemo(() => {
    if (!data || data.length === 0) return [];
    const sorted = [...data].sort((a, b) => String(a.date).localeCompare(String(b.date)));
    return sorted.map((d) => {
      const c = typeof d.close === 'number' && Number.isFinite(d.close) ? d.close : null;
      const o = typeof d.open === 'number' && Number.isFinite(d.open) ? d.open : c;
      const rawH = typeof d.high === 'number' && Number.isFinite(d.high) ? d.high : c;
      const rawL = typeof d.low === 'number' && Number.isFinite(d.low) ? d.low : c;
      const h = c != null && o != null && rawH != null ? Math.max(rawH, o, c) : rawH;
      const l = c != null && o != null && rawL != null ? Math.min(rawL, o, c) : rawL;
      const vol = typeof d.volume === 'number' && Number.isFinite(d.volume) && d.volume >= 0 ? d.volume : 0;
      const isUpDay = o != null && c != null ? c >= o : true;
      return {
        ...d,
        open: o,
        high: h,
        low: l,
        close: c,
        volume: vol,
        isUpDay,
        candleRange: l != null && h != null ? [l, h] : null,
      };
    });
  }, [data]);

  const isCustomDateInvalid =
    activeTimeframe === 'Custom' && Boolean(customStartDate && customEndDate && customStartDate > customEndDate);

  // Slice data strictly via ISO YYYY-MM-DD strings (immune to client timezone shifts)
  const filteredData = useMemo(() => {
    if (!normalizedData.length) return [];
    if (activeTimeframe === '5Y') return normalizedData;
    if (activeTimeframe === '5D') return normalizedData.slice(-5);

    if (activeTimeframe === 'Custom') {
      if (!customStartDate || !customEndDate || customStartDate > customEndDate) return [];
      return normalizedData.filter((d) => d.date >= customStartDate && d.date <= customEndDate);
    }

    const latestDateStr = normalizedData[normalizedData.length - 1].date;
    let startStr = latestDateStr;
    if (activeTimeframe === '1M') startStr = shiftIsoDate(latestDateStr, { months: 1 });
    else if (activeTimeframe === '3M') startStr = shiftIsoDate(latestDateStr, { months: 3 });
    else if (activeTimeframe === '6M') startStr = shiftIsoDate(latestDateStr, { months: 6 });
    else if (activeTimeframe === '1Y') startStr = shiftIsoDate(latestDateStr, { years: 1 });
    else if (activeTimeframe === '3Y') startStr = shiftIsoDate(latestDateStr, { years: 3 });

    return normalizedData.filter((d) => d.date >= startStr);
  }, [normalizedData, activeTimeframe, customStartDate, customEndDate]);

  // Price Y-axis domain derived strictly from currently VISIBLE overlays
  const priceDomain = useMemo(() => {
    if (!filteredData.length) return [0, 100];
    let minVal = Infinity;
    let maxVal = -Infinity;

    const consider = (v) => {
      if (typeof v === 'number' && Number.isFinite(v)) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    };

    for (const d of filteredData) {
      if (showPrice) {
        if (priceChartStyle === 'candle') {
          consider(d.low);
          consider(d.high);
        } else {
          consider(d.close);
        }
      }
      if (showMa20) consider(d.ma20);
      if (showMa50) consider(d.ma50);
      if (showMa100) consider(d.ma100);
      if (showMa200) consider(d.ma200);
      if (showBollinger) {
        consider(d.lowerBand);
        consider(d.upperBand);
      }
    }

    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 100];
    const span = maxVal - minVal;
    const pad = span > 0 ? span * 0.05 : Math.max(Math.abs(minVal) * 0.02, 1);
    const lo = minVal >= 0 ? Math.max(0, minVal - pad) : minVal - pad;
    const hi = maxVal + pad;
    return [lo, hi];
  }, [
    filteredData,
    showPrice,
    priceChartStyle,
    showMa20,
    showMa50,
    showMa100,
    showMa200,
    showBollinger,
  ]);

  const avgVol = useMemo(() => {
    const valid = filteredData.filter((d) => typeof d.volume === 'number' && Number.isFinite(d.volume));
    if (!valid.length) return 0;
    return valid.reduce((s, d) => s + d.volume, 0) / valid.length;
  }, [filteredData]);

  // Apply quick presets
  const applyPreset = useCallback((preset) => {
    setActivePreset(preset);
    if (preset === 'clean') {
      setShowPrice(true);
      setShowVolumeUnderPrice(false);
      setShowMa20(false);
      setShowMa50(false);
      setShowMa100(false);
      setShowMa200(false);
      setShowBollinger(false);
    } else if (preset === 'price_vol') {
      setShowPrice(true);
      setShowVolumeUnderPrice(true);
      setShowMa20(false);
      setShowMa50(false);
      setShowMa100(false);
      setShowMa200(false);
      setShowBollinger(false);
    } else if (preset === 'trend') {
      setShowPrice(true);
      setShowVolumeUnderPrice(true);
      setShowMa20(true);
      setShowMa50(true);
      setShowMa100(false);
      setShowMa200(true);
      setShowBollinger(false);
    } else if (preset === 'full') {
      setShowPrice(true);
      setShowVolumeUnderPrice(true);
      setShowMa20(true);
      setShowMa50(true);
      setShowMa100(true);
      setShowMa200(true);
      setShowBollinger(true);
    }
  }, []);

  const toggleOverlay = useCallback((setter, currentValue) => {
    setter(!currentValue);
    setActivePreset('custom');
  }, []);

  const hasAnyPriceOverlay =
    showPrice || showMa20 || showMa50 || showMa100 || showMa200 || showBollinger;

  useToolbarRovingFocus(timeframeToolbarRef, `${mounted}-${activeTimeframe}-${filteredData.length}`);
  useToolbarRovingFocus(
    optionsToolbarRef,
    `${mounted}-${activePreset}-${priceChartStyle}-${showPrice}-${showVolumeUnderPrice}-${showVolMa20}-${showMa20}-${showMa50}-${showMa100}-${showMa200}-${showBollinger}`
  );
  useToolbarRovingFocus(
    oscillatorToolbarRef,
    `${mounted}-${showRsiSubChart}-${showMacdSubChart}-${showAdxSubChart}`
  );

  if (!mounted) return null;

  if (loading) {
    return (
      <div className="h-96 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <div className="flex items-center gap-2 text-slate-400">
          <RefreshCw className="h-5 w-5 animate-spin" aria-hidden="true" />
          <span className="text-sm">Loading chart data...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-32 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <div className="flex items-center gap-2 text-rose-400 text-sm">
          <AlertTriangle className="h-5 w-5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      </div>
    );
  }

  if (!normalizedData.length) {
    return (
      <div className="h-32 w-full flex items-center justify-center bg-slate-900/40 rounded-xl border border-slate-800">
        <span className="text-slate-400 text-sm">No chart data available</span>
      </div>
    );
  }

  const latestIndex = filteredData.length - 1;
  const activePoint = hoveredData || (latestIndex >= 0 ? filteredData[latestIndex] : {});
  const hoveredIdx = hoveredData ? filteredData.findIndex((d) => d.date === hoveredData.date) : -1;
  const prevIdx = hoveredData ? Math.max(0, hoveredIdx - 1) : Math.max(0, latestIndex - 1);
  const prevPoint = latestIndex >= 0 ? filteredData[prevIdx] : null;

  const currentClose = activePoint.close ?? '--';
  const currentOpen = activePoint.open ?? currentClose;
  const currentHigh = activePoint.high ?? currentClose;
  const currentLow = activePoint.low ?? currentClose;
  const currentVol = activePoint.volume !== undefined ? activePoint.volume : '--';

  let sessionDiff = null;
  let sessionPct = null;
  if (
    typeof currentClose === 'number' &&
    prevPoint &&
    typeof prevPoint.close === 'number' &&
    prevPoint.close > 0 &&
    (hoveredData ? hoveredIdx > 0 : latestIndex > 0)
  ) {
    sessionDiff = currentClose - prevPoint.close;
    sessionPct = (sessionDiff / prevPoint.close) * 100;
  } else if (typeof currentClose === 'number' && typeof currentOpen === 'number' && currentOpen > 0) {
    sessionDiff = currentClose - currentOpen;
    sessionPct = (sessionDiff / currentOpen) * 100;
  }

  const isUpSession = sessionDiff !== null ? sessionDiff >= 0 : true;

  // Thin out x-axis labels — max 8 labels regardless of data length
  const tickInterval = Math.max(1, Math.floor(filteredData.length / 8));
  const xTicks = filteredData.filter((_, i) => i % tickInterval === 0).map((d) => d.date);

  const handleExportChartCSV = () => {
    if (!filteredData.length) {
      setStatusMessage('No rows in the selected range to export');
      return;
    }
    try {
      const cleanTicker = (ticker || 'stock').replace(/[^a-zA-Z0-9_-]/g, '_');
      const headers = [
        'Date',
        'Open',
        'High',
        'Low',
        'Close',
        'Volume',
        'Volume_MA20',
        'MA_20',
        'MA_50',
        'MA_100',
        'MA_200',
        'BB_Upper',
        'BB_Lower',
        'RSI',
        'MACD',
        'MACD_Signal',
        'MACD_Hist',
        'ADX',
        'ATR',
        'OBV',
      ];
      const rows = filteredData.map((d) => [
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
        d.obv ?? '',
      ]);

      const csvContent = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
      const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.setAttribute('href', url);
      link.setAttribute('download', `${cleanTicker}_technical_history_${activeTimeframe}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
      setStatusMessage(`Exported ${filteredData.length} sessions for ${cleanTicker} to CSV`);
    } catch {
      setStatusMessage('CSV export failed');
    }
  };

  const axisProps = {
    stroke: '#334155',
    fontSize: 10,
    tickLine: false,
    tick: { fill: '#64748b' },
  };

  const syncHoverHandler = (e) => {
    if (e && e.activePayload && e.activePayload.length > 0) {
      setHoveredData(e.activePayload[0].payload);
    }
  };

  const clearHover = () => setHoveredData(null);

  const visibleOscillatorsCount = [showRsiSubChart, showMacdSubChart, showAdxSubChart].filter(Boolean).length;
  const allOscillatorsOn = visibleOscillatorsCount === 3;

  return (
    <div className="space-y-4 w-full">
      {/* Live region outside toolbars for action confirmations */}
      <p role="status" aria-live="polite" className="sr-only">
        {statusMessage}
      </p>

      {/* Main Chart Card */}
      <div className="bg-slate-900/60 rounded-xl p-4 sm:p-5 border border-slate-800/80 shadow-lg space-y-3.5 backdrop-blur-sm">
        {/* Top Header Row: Title + Verified OHLCV + Timeframes */}
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base sm:text-lg font-bold text-white tracking-tight">
                Live {companyName || ticker.replace('.NS', '').replace('.BO', '')} Share Price Chart
              </h2>
              <InfoBadge infoKey="candlestick_chart" />
            </div>

            {/* Mathematically Verified O H L C Vol 200 DMA Strip */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 mt-2 text-xs">
              {activePoint.date && (
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800/80 text-slate-300 border border-slate-700/50">
                  {activePoint.date}
                </span>
              )}
              <span className="text-slate-400">
                O{' '}
                <span className="font-semibold text-slate-100 font-mono ml-0.5">
                  {typeof currentOpen === 'number' ? `${currSym}${currentOpen.toFixed(2)}` : currentOpen}
                </span>
              </span>
              <span className="text-slate-400">
                H{' '}
                <span className="font-semibold text-slate-100 font-mono ml-0.5">
                  {typeof currentHigh === 'number' ? `${currSym}${currentHigh.toFixed(2)}` : currentHigh}
                </span>
              </span>
              <span className="text-slate-400">
                L{' '}
                <span className="font-semibold text-slate-100 font-mono ml-0.5">
                  {typeof currentLow === 'number' ? `${currSym}${currentLow.toFixed(2)}` : currentLow}
                </span>
              </span>
              <span className="text-slate-400">
                C{' '}
                <span
                  className={`font-semibold font-mono ml-0.5 ${
                    isUpSession ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {typeof currentClose === 'number' ? `${currSym}${currentClose.toFixed(2)}` : currentClose}
                </span>
              </span>
              {sessionDiff !== null && (
                <span
                  className={`font-mono text-[11px] font-semibold px-1.5 py-0.5 rounded ${
                    isUpSession ? 'bg-emerald-500/10 text-emerald-400' : 'bg-rose-500/10 text-rose-400'
                  }`}
                >
                  {sessionDiff >= 0 ? '+' : ''}
                  {sessionDiff.toFixed(2)} ({sessionPct >= 0 ? '+' : ''}
                  {sessionPct.toFixed(2)}%)
                </span>
              )}
              <span className="text-slate-400">
                VOL{' '}
                <span className="font-semibold text-teal-300 font-mono ml-0.5">
                  {formatVol(currentVol, isUS)}
                </span>
              </span>
              {activePoint.ma200 !== undefined && activePoint.ma200 !== null && (
                <span className="text-amber-400/90 font-medium">
                  200 DMA{' '}
                  <span className="font-semibold text-amber-300 font-mono ml-0.5">
                    {formatPrice(activePoint.ma200, currSym)}
                  </span>
                </span>
              )}
            </div>
          </div>

          {/* Timeframe & Export Toolbar */}
          <div
            ref={timeframeToolbarRef}
            role="toolbar"
            focusgroup="toolbar wrap"
            aria-label="Chart timeframe and CSV export controls"
            className="flex flex-wrap items-center gap-2 max-w-full py-0.5"
          >
            <div
              role="group"
              aria-label="Timeframe range"
              className="flex flex-wrap items-center bg-slate-800/80 rounded-lg p-0.5 border border-slate-700/60 gap-0.5 shadow-inner"
            >
              {TIMEFRAME_OPTIONS.map((tf) => {
                const isSelected = activeTimeframe === tf.id;
                return (
                  <button
                    key={tf.id}
                    type="button"
                    aria-pressed={isSelected}
                    title={tf.hint}
                    onClick={() => {
                      setActiveTimeframe(tf.id);
                      setHoveredData(null);
                    }}
                    className={`min-h-[28px] min-w-[30px] px-2.5 py-1 text-[11px] font-semibold rounded-md transition cursor-pointer touch-manipulation border border-transparent aria-pressed:bg-blue-600 aria-pressed:text-white aria-pressed:shadow-sm ${FOCUS_RING_CLS} ${
                      isSelected ? '' : 'text-slate-400 hover:text-white hover:bg-slate-700/50'
                    }`}
                  >
                    {tf.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleExportChartCSV}
              title="Export visible OHLCV and technical indicator series to CSV"
              className={`min-h-[28px] flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-slate-800/80 hover:bg-emerald-600/20 text-slate-300 hover:text-emerald-400 border border-slate-700/60 hover:border-emerald-500/30 transition-all cursor-pointer shadow-sm touch-manipulation ${FOCUS_RING_CLS}`}
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Export CSV</span>
            </button>
          </div>
        </div>

        {/* Custom Range Picker inputs */}
        {activeTimeframe === 'Custom' && (
          <div className="flex flex-wrap items-center gap-3 p-3 bg-slate-800/40 rounded-lg border border-slate-700/50">
            <div className="flex items-center gap-2">
              <label htmlFor="chart-custom-start" className="text-[10px] text-slate-400 font-bold uppercase">
                Start Date
              </label>
              <input
                id="chart-custom-start"
                type="date"
                value={customStartDate}
                max={customEndDate || undefined}
                onChange={(e) => {
                  setCustomStartDate(e.target.value);
                  setHoveredData(null);
                }}
                className={`bg-slate-900 border border-slate-700 text-white rounded px-2.5 py-1 text-xs ${FOCUS_RING_CLS}`}
              />
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="chart-custom-end" className="text-[10px] text-slate-400 font-bold uppercase">
                End Date
              </label>
              <input
                id="chart-custom-end"
                type="date"
                value={customEndDate}
                min={customStartDate || undefined}
                onChange={(e) => {
                  setCustomEndDate(e.target.value);
                  setHoveredData(null);
                }}
                className={`bg-slate-900 border border-slate-700 text-white rounded px-2.5 py-1 text-xs ${FOCUS_RING_CLS}`}
              />
            </div>
            {isCustomDateInvalid && (
              <span role="alert" className="text-xs text-rose-400 font-medium">
                Start date must be on or before end date.
              </span>
            )}
          </div>
        )}

        {/* ── INTERACTIVE CHART OPTIONS TOOLBAR (User Controls What Appears On & Under Chart) ── */}
        <div
          ref={optionsToolbarRef}
          role="toolbar"
          focusgroup="toolbar wrap"
          aria-label="Chart display customization options"
          className="pt-2.5 border-t border-slate-800/80 space-y-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            {/* Presets Group */}
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="View presets">
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider flex items-center gap-1 mr-0.5">
                <SlidersHorizontal className="w-3 h-3 text-slate-400" aria-hidden="true" />
                <span>View:</span>
              </span>
              <div className="flex flex-wrap items-center bg-slate-800/70 rounded-lg p-0.5 border border-slate-700/60 gap-1">
                {[
                  {
                    id: 'price_vol',
                    label: 'Price + Volume',
                    hint: 'Clean price chart with synchronized volume bars underneath',
                    activeCls: 'aria-pressed:bg-teal-500/20 aria-pressed:text-teal-300 aria-pressed:border-teal-500/40',
                  },
                  {
                    id: 'clean',
                    label: 'Price Only',
                    hint: 'Just the price curve without volume or indicator overlays',
                    activeCls: 'aria-pressed:bg-emerald-500/20 aria-pressed:text-emerald-300 aria-pressed:border-emerald-500/40',
                  },
                  {
                    id: 'trend',
                    label: 'Core Trend',
                    hint: 'Price, Volume, and key 20/50/200 Moving Averages',
                    activeCls: 'aria-pressed:bg-blue-500/20 aria-pressed:text-blue-300 aria-pressed:border-blue-500/40',
                  },
                  {
                    id: 'full',
                    label: 'All Overlays',
                    hint: 'Price, Volume, all Moving Averages, and Bollinger Bands',
                    activeCls: 'aria-pressed:bg-purple-500/20 aria-pressed:text-purple-300 aria-pressed:border-purple-500/40',
                  },
                ].map((preset) => {
                  const selected = activePreset === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      aria-pressed={selected}
                      title={preset.hint}
                      onClick={() => applyPreset(preset.id)}
                      className={`min-h-[28px] px-2.5 py-1 text-[11px] font-medium rounded-md transition cursor-pointer border border-transparent aria-pressed:font-semibold ${preset.activeCls} ${FOCUS_RING_CLS} ${
                        selected ? '' : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Price Style Selector */}
            <div
              role="group"
              aria-label="Price plot style"
              className="flex items-center gap-1 text-[11px] bg-slate-800/60 p-0.5 rounded-lg border border-slate-700/60"
            >
              <span className="text-slate-400 text-[10px] uppercase font-bold px-1.5">Style:</span>
              {[
                { id: 'area', label: 'Area', icon: null },
                { id: 'line', label: 'Line', icon: TrendingUp },
                { id: 'candle', label: 'Candles', icon: CandlestickChart },
              ].map((st) => {
                const Icon = st.icon;
                const selected = priceChartStyle === st.id;
                return (
                  <button
                    key={st.id}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => {
                      setPriceChartStyle(st.id);
                      if (!showPrice) setShowPrice(true);
                    }}
                    className={`min-h-[28px] px-2 py-0.5 rounded-md cursor-pointer transition flex items-center gap-1 border border-transparent aria-pressed:bg-emerald-500/20 aria-pressed:text-emerald-300 aria-pressed:border-emerald-500/40 aria-pressed:font-semibold ${FOCUS_RING_CLS} ${
                      selected ? '' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {Icon && <Icon className="w-3 h-3" aria-hidden="true" />}
                    <span>{st.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Multi-Select Layer & Volume Toggles */}
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5" role="group" aria-label="Chart layers and indicators">
            <span className="text-[10px] text-slate-400 uppercase font-bold mr-1 flex items-center gap-1">
              <Layers className="w-3 h-3 text-slate-400" aria-hidden="true" />
              <span>Show on Chart:</span>
            </span>

            {[
              {
                label: 'Price',
                active: showPrice,
                dotCls: 'bg-emerald-400',
                onCls: 'aria-pressed:bg-emerald-950/50 aria-pressed:text-emerald-300 aria-pressed:border-emerald-500/50',
                onClick: () => toggleOverlay(setShowPrice, showPrice),
              },
              {
                label: 'Volume (Under)',
                active: showVolumeUnderPrice,
                icon: BarChart3,
                dotCls: 'bg-teal-400',
                onCls: 'aria-pressed:bg-teal-950/50 aria-pressed:text-teal-300 aria-pressed:border-teal-500/50',
                onClick: () => toggleOverlay(setShowVolumeUnderPrice, showVolumeUnderPrice),
              },
              {
                label: 'MA 20',
                active: showMa20,
                dotCls: 'bg-blue-500',
                onCls: 'aria-pressed:bg-blue-950/50 aria-pressed:text-blue-300 aria-pressed:border-blue-500/50',
                onClick: () => toggleOverlay(setShowMa20, showMa20),
              },
              {
                label: 'MA 50',
                active: showMa50,
                dotCls: 'bg-orange-500',
                onCls: 'aria-pressed:bg-orange-950/50 aria-pressed:text-orange-300 aria-pressed:border-orange-500/50',
                onClick: () => toggleOverlay(setShowMa50, showMa50),
              },
              {
                label: 'MA 100',
                active: showMa100,
                dotCls: 'bg-purple-500',
                onCls: 'aria-pressed:bg-purple-950/50 aria-pressed:text-purple-300 aria-pressed:border-purple-500/50',
                onClick: () => toggleOverlay(setShowMa100, showMa100),
              },
              {
                label: 'MA 200 (Golden/Death)',
                active: showMa200,
                dotCls: 'bg-amber-400',
                onCls: 'aria-pressed:bg-amber-950/50 aria-pressed:text-amber-300 aria-pressed:border-amber-500/50',
                onClick: () => toggleOverlay(setShowMa200, showMa200),
              },
              {
                label: 'Bollinger Bands',
                active: showBollinger,
                dotCls: 'bg-sky-400',
                onCls: 'aria-pressed:bg-sky-950/50 aria-pressed:text-sky-300 aria-pressed:border-sky-500/50',
                onClick: () => toggleOverlay(setShowBollinger, showBollinger),
              },
            ].map((item) => {
              const ItemIcon = item.icon;
              return (
                <button
                  key={item.label}
                  type="button"
                  aria-pressed={item.active}
                  onClick={item.onClick}
                  className={`min-h-[28px] px-2.5 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer flex items-center gap-1.5 border ${
                    item.onCls
                  } ${FOCUS_RING_CLS} ${
                    item.active
                      ? ''
                      : 'bg-slate-800/40 text-slate-400 border-slate-700/40 hover:text-slate-200'
                  }`}
                >
                  {ItemIcon ? (
                    <ItemIcon className="w-3 h-3 text-teal-400 shrink-0" aria-hidden="true" />
                  ) : (
                    <span className={`w-2 h-2 rounded-full shrink-0 ${item.dotCls}`} aria-hidden="true" />
                  )}
                  <span>{item.label}</span>
                  {item.active ? (
                    <Eye className="w-3 h-3 opacity-75" aria-hidden="true" />
                  ) : (
                    <EyeOff className="w-3 h-3 opacity-40" aria-hidden="true" />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* ── UNIFIED CHART CANVAS: Main Price Plot + Synchronized Volume Strip Directly Under Price ── */}
        <div className="bg-slate-950/75 rounded-xl p-3 border border-slate-800/90 shadow-inner space-y-1">
          {filteredData.length === 0 ? (
            <div className="h-[280px] flex flex-col items-center justify-center gap-2 text-slate-400 text-sm">
              <p>No trading sessions found for this selected date window.</p>
              <button
                type="button"
                onClick={() => setActiveTimeframe('1Y')}
                className={`min-h-[28px] px-3 py-1 rounded-md bg-blue-600/20 text-blue-300 border border-blue-500/40 text-xs font-semibold hover:bg-blue-600/30 transition cursor-pointer ${FOCUS_RING_CLS}`}
              >
                Reset to 1Y
              </button>
            </div>
          ) : (
            <>
              {/* 1. Primary Price Chart Canvas */}
              {!hasAnyPriceOverlay ? (
                <div className="h-[220px] flex flex-col items-center justify-center gap-2 text-slate-400 text-xs border border-dashed border-slate-800 rounded-lg">
                  <p>All price and indicator overlays are hidden.</p>
                  <button
                    type="button"
                    onClick={() => setShowPrice(true)}
                    className={`min-h-[28px] px-3 py-1 rounded-md bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 font-semibold hover:bg-emerald-500/30 transition cursor-pointer ${FOCUS_RING_CLS}`}
                  >
                    Show Price
                  </button>
                </div>
              ) : (
                <ChartContainer height={showVolumeUnderPrice ? 280 : 320}>
                  {(width, height) => (
                    <ComposedChart
                      width={width}
                      height={height}
                      data={filteredData}
                      syncId="stockChartMain"
                      margin={{ top: 10, right: 12, left: -10, bottom: 0 }}
                      onMouseMove={syncHoverHandler}
                      onMouseLeave={clearHover}
                    >
                      <defs>
                        <linearGradient id="priceAreaGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#10b981" stopOpacity={0.28} />
                          <stop offset="95%" stopColor="#10b981" stopOpacity={0.02} />
                        </linearGradient>
                      </defs>

                      <XAxis
                        dataKey="date"
                        {...axisProps}
                        ticks={xTicks}
                        hide={showVolumeUnderPrice}
                      />

                      <YAxis
                        yAxisId="price"
                        domain={priceDomain}
                        {...axisProps}
                        tickFormatter={(v) =>
                          `${currSym}${Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 })}`
                        }
                        width={68}
                      />

                      <Tooltip
                        content={<CustomTooltip currSym={currSym} isUS={isUS} includeOHLC />}
                      />

                      {/* Bollinger Bands */}
                      {showBollinger && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="upperBand"
                          stroke="#38bdf8"
                          strokeWidth={1.1}
                          strokeDasharray="3 3"
                          dot={false}
                          isAnimationActive={false}
                          name="BB Upper"
                        />
                      )}
                      {showBollinger && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="lowerBand"
                          stroke="#38bdf8"
                          strokeWidth={1.1}
                          strokeDasharray="3 3"
                          dot={false}
                          isAnimationActive={false}
                          name="BB Lower"
                        />
                      )}

                      {/* Primary Price Plot: Area / Line / Candlesticks */}
                      {showPrice && priceChartStyle === 'area' && (
                        <Area
                          yAxisId="price"
                          type="monotone"
                          dataKey="close"
                          baseValue={priceDomain[0]}
                          stroke="#10b981"
                          strokeWidth={2}
                          fillOpacity={1}
                          fill="url(#priceAreaGrad)"
                          dot={false}
                          isAnimationActive={false}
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
                          isAnimationActive={false}
                          name="Price (Close)"
                        />
                      )}
                      {showPrice && priceChartStyle === 'candle' && (
                        <Bar
                          yAxisId="price"
                          dataKey="candleRange"
                          name="OHLC Candle"
                          maxBarSize={14}
                          isAnimationActive={false}
                          shape={<CandlestickShape />}
                        />
                      )}

                      {/* Moving Averages */}
                      {showMa20 && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="ma20"
                          stroke="#3b82f6"
                          strokeWidth={1.3}
                          dot={false}
                          isAnimationActive={false}
                          name="MA 20"
                        />
                      )}
                      {showMa50 && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="ma50"
                          stroke="#f97316"
                          strokeWidth={1.3}
                          dot={false}
                          isAnimationActive={false}
                          name="MA 50"
                        />
                      )}
                      {showMa100 && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="ma100"
                          stroke="#8b5cf6"
                          strokeWidth={1.3}
                          dot={false}
                          isAnimationActive={false}
                          name="MA 100"
                        />
                      )}
                      {showMa200 && (
                        <Line
                          yAxisId="price"
                          type="monotone"
                          dataKey="ma200"
                          stroke="#eab308"
                          strokeWidth={1.5}
                          strokeDasharray="4 3"
                          dot={false}
                          isAnimationActive={false}
                          name="MA 200 (Golden/Death Cross)"
                        />
                      )}
                    </ComposedChart>
                  )}
                </ChartContainer>
              )}

              {/* 2. Synchronized Volume Strip Directly Under Price Chart */}
              {showVolumeUnderPrice && (
                <div className="pt-2.5 border-t border-slate-800/80 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2 px-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                        <BarChart3 className="w-3.5 h-3.5 text-teal-400" aria-hidden="true" />
                        <span>Volume</span>
                      </h3>
                      <InfoBadge infoKey="volume" />
                      <span className="text-[11px] text-slate-400">
                        <span className="text-emerald-400">Green</span>: Close ≥ Open ·{' '}
                        <span className="text-rose-400">Red</span>: Close &lt; Open
                      </span>
                    </div>
                    <div className="flex items-center gap-2 text-[11px]">
                      <span className="text-slate-400 font-mono">
                        Window Avg: <span className="text-slate-200">{formatVol(avgVol, isUS)}</span>
                      </span>
                      <button
                        type="button"
                        aria-pressed={showVolMa20}
                        onClick={() => setShowVolMa20(!showVolMa20)}
                        className={`min-h-[24px] px-2 py-0.5 rounded text-[10px] font-semibold transition cursor-pointer border border-slate-700/60 aria-pressed:bg-amber-500/20 aria-pressed:text-amber-300 aria-pressed:border-amber-500/40 ${FOCUS_RING_CLS} ${
                          showVolMa20 ? '' : 'bg-slate-800/50 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        Vol MA20
                      </button>
                    </div>
                  </div>

                  <ChartContainer height={116}>
                    {(width, height) => (
                      <ComposedChart
                        width={width}
                        height={height}
                        data={filteredData}
                        syncId="stockChartMain"
                        margin={{ top: 4, right: 12, left: -10, bottom: 0 }}
                        onMouseMove={syncHoverHandler}
                        onMouseLeave={clearHover}
                      >
                        <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                        <YAxis
                          {...axisProps}
                          tickFormatter={(v) => formatVol(v, isUS)}
                          width={68}
                        />
                        <Tooltip content={<CustomTooltip currSym={currSym} isUS={isUS} />} />
                        <ReferenceLine
                          y={avgVol}
                          stroke="#64748b"
                          strokeDasharray="3 3"
                          ifOverflow="extendDomain"
                        />
                        <Bar
                          dataKey="volume"
                          name="Volume"
                          maxBarSize={8}
                          radius={[2, 2, 0, 0]}
                          isAnimationActive={false}
                        >
                          {filteredData.map((entry, i) => (
                            <Cell
                              key={`vol-${entry.date || i}`}
                              fill={entry.isUpDay ? '#10b981' : '#f43f5e'}
                              fillOpacity={0.8}
                            />
                          ))}
                        </Bar>
                        {showVolMa20 && (
                          <Line
                            type="monotone"
                            dataKey="volumeMa20"
                            stroke="#facc15"
                            strokeWidth={1.5}
                            dot={false}
                            isAnimationActive={false}
                            name="Vol MA20"
                          />
                        )}
                      </ComposedChart>
                    )}
                  </ChartContainer>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* ── SUB-CHARTS OSCILLATORS PANEL SELECTOR BAR ── */}
      <div className="bg-slate-900/40 rounded-xl p-3 border border-slate-800/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-expanded={showOscillatorsSection}
            onClick={() => setShowOscillatorsSection(!showOscillatorsSection)}
            className={`min-h-[28px] flex items-center gap-1.5 text-xs font-semibold text-slate-300 hover:text-white transition cursor-pointer px-1 rounded ${FOCUS_RING_CLS}`}
          >
            {showOscillatorsSection ? (
              <ChevronUp className="w-3.5 h-3.5 text-blue-400" aria-hidden="true" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5 text-blue-400" aria-hidden="true" />
            )}
            <span>Technical Oscillators & Sub-Panels</span>
          </button>
          <span className="text-[11px] text-slate-400 font-medium">
            ({visibleOscillatorsCount}/3 visible)
          </span>
        </div>

        {/* Quick toggles for individual sub-charts */}
        <div
          ref={oscillatorToolbarRef}
          role="toolbar"
          focusgroup="toolbar wrap"
          aria-label="Oscillator sub-panel visibility controls"
          className="flex flex-wrap items-center gap-1.5"
        >
          <button
            type="button"
            onClick={() => {
              const nextState = !allOscillatorsOn;
              setShowRsiSubChart(nextState);
              setShowMacdSubChart(nextState);
              setShowAdxSubChart(nextState);
              if (nextState) setShowOscillatorsSection(true);
            }}
            className={`min-h-[28px] px-2.5 py-0.5 rounded text-[11px] font-semibold bg-slate-800 hover:bg-slate-700 text-slate-300 transition cursor-pointer border border-slate-700/60 ${FOCUS_RING_CLS}`}
          >
            {allOscillatorsOn ? 'Hide All' : 'Show All'}
          </button>

          <button
            type="button"
            aria-pressed={showRsiSubChart}
            onClick={() => {
              setShowRsiSubChart(!showRsiSubChart);
              setShowOscillatorsSection(true);
            }}
            className={`min-h-[28px] px-2.5 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer border aria-pressed:bg-indigo-500/20 aria-pressed:text-indigo-300 aria-pressed:border-indigo-500/40 ${FOCUS_RING_CLS} ${
              showRsiSubChart ? '' : 'bg-slate-800/40 text-slate-400 border-slate-700/40 hover:text-slate-200'
            }`}
          >
            RSI (14)
          </button>

          <button
            type="button"
            aria-pressed={showMacdSubChart}
            onClick={() => {
              setShowMacdSubChart(!showMacdSubChart);
              setShowOscillatorsSection(true);
            }}
            className={`min-h-[28px] px-2.5 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer border aria-pressed:bg-rose-500/20 aria-pressed:text-rose-300 aria-pressed:border-rose-500/40 ${FOCUS_RING_CLS} ${
              showMacdSubChart ? '' : 'bg-slate-800/40 text-slate-400 border-slate-700/40 hover:text-slate-200'
            }`}
          >
            MACD
          </button>

          <button
            type="button"
            aria-pressed={showAdxSubChart}
            onClick={() => {
              setShowAdxSubChart(!showAdxSubChart);
              setShowOscillatorsSection(true);
            }}
            className={`min-h-[28px] px-2.5 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer border aria-pressed:bg-purple-500/20 aria-pressed:text-purple-300 aria-pressed:border-purple-500/40 ${FOCUS_RING_CLS} ${
              showAdxSubChart ? '' : 'bg-slate-800/40 text-slate-400 border-slate-700/40 hover:text-slate-200'
            }`}
          >
            ADX Trend
          </button>
        </div>
      </div>

      {/* ── Sub-Charts Oscillators Section ── */}
      {showOscillatorsSection && filteredData.length > 0 && visibleOscillatorsCount > 0 && (
        <div className="space-y-4">
          {/* Sub-Panels 1 & 2: RSI + MACD Grid */}
          {(showRsiSubChart || showMacdSubChart) && (
            <div
              className={`grid grid-cols-1 ${
                showRsiSubChart && showMacdSubChart ? 'md:grid-cols-2' : 'grid-cols-1'
              } gap-4`}
              style={{ minWidth: 0 }}
            >
              {/* RSI (14) */}
              {showRsiSubChart && (
                <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-semibold text-slate-300">RSI (14)</h3>
                      <InfoBadge infoKey="rsi_indicator" />
                    </div>
                    <button
                      type="button"
                      aria-label="Hide RSI (14) panel"
                      onClick={() => setShowRsiSubChart(false)}
                      className={`min-h-[24px] min-w-[24px] flex items-center justify-center rounded text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      <X className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                  <ChartContainer height={160}>
                    {(width, height) => (
                      <ComposedChart
                        width={width}
                        height={height}
                        data={filteredData}
                        syncId="stockChartMain"
                        margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                        onMouseMove={syncHoverHandler}
                        onMouseLeave={clearHover}
                      >
                        <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                        <YAxis domain={[0, 100]} {...axisProps} width={36} />
                        <Tooltip content={<CustomTooltip currSym={currSym} isUS={isUS} />} />
                        <ReferenceLine
                          y={70}
                          stroke="#ef4444"
                          strokeDasharray="4 3"
                          label={{ value: '70', fill: '#ef4444', fontSize: 9, position: 'insideTopRight' }}
                        />
                        <ReferenceLine
                          y={30}
                          stroke="#3b82f6"
                          strokeDasharray="4 3"
                          label={{ value: '30', fill: '#3b82f6', fontSize: 9, position: 'insideBottomRight' }}
                        />
                        <ReferenceLine y={50} stroke="#475569" strokeDasharray="2 4" />
                        <Line
                          type="monotone"
                          dataKey="rsi"
                          stroke="#818cf8"
                          strokeWidth={2}
                          dot={false}
                          isAnimationActive={false}
                          name="RSI"
                        />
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
                      type="button"
                      aria-label="Hide MACD panel"
                      onClick={() => setShowMacdSubChart(false)}
                      className={`min-h-[24px] min-w-[24px] flex items-center justify-center rounded text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition cursor-pointer ${FOCUS_RING_CLS}`}
                    >
                      <X className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                  <ChartContainer height={160}>
                    {(width, height) => (
                      <ComposedChart
                        width={width}
                        height={height}
                        data={filteredData}
                        syncId="stockChartMain"
                        margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                        onMouseMove={syncHoverHandler}
                        onMouseLeave={clearHover}
                      >
                        <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                        <YAxis {...axisProps} width={48} />
                        <Tooltip content={<CustomTooltip currSym={currSym} isUS={isUS} />} />
                        <ReferenceLine y={0} stroke="#475569" />
                        <Bar
                          dataKey="macdHist"
                          name="Histogram"
                          maxBarSize={4}
                          radius={[2, 2, 0, 0]}
                          isAnimationActive={false}
                        >
                          {filteredData.map((entry, i) => (
                            <Cell
                              key={`h-${entry.date || i}`}
                              fill={entry.macdHist >= 0 ? '#10b981' : '#f43f5e'}
                              fillOpacity={0.65}
                            />
                          ))}
                        </Bar>
                        <Line
                          type="monotone"
                          dataKey="macd"
                          stroke="#f43f5e"
                          strokeWidth={1.5}
                          dot={false}
                          isAnimationActive={false}
                          name="MACD"
                        />
                        <Line
                          type="monotone"
                          dataKey="macdSignal"
                          stroke="#06b6d4"
                          strokeWidth={1.5}
                          dot={false}
                          isAnimationActive={false}
                          name="Signal"
                        />
                      </ComposedChart>
                    )}
                  </ChartContainer>
                </div>
              )}
            </div>
          )}

          {/* Sub-Panel 3: ADX Trend Strength */}
          {showAdxSubChart && (
            <div className="bg-slate-900/60 rounded-xl p-4 border border-slate-800/80 shadow-md">
              <div className="flex items-center justify-between mb-2">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-sm font-semibold text-slate-300">ADX — Trend Strength</h3>
                  <InfoBadge infoKey="adx_indicator" />
                  <span className="text-slate-400 font-normal text-xs">
                    &lt;15 no trend · 15-25 developing · &gt;25 strong
                  </span>
                </div>
                <button
                  type="button"
                  aria-label="Hide ADX Trend panel"
                  onClick={() => setShowAdxSubChart(false)}
                  className={`min-h-[24px] min-w-[24px] flex items-center justify-center rounded text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition cursor-pointer ${FOCUS_RING_CLS}`}
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
              <ChartContainer height={128}>
                {(width, height) => (
                  <ComposedChart
                    width={width}
                    height={height}
                    data={filteredData}
                    syncId="stockChartMain"
                    margin={{ top: 5, right: 12, left: -10, bottom: 0 }}
                    onMouseMove={syncHoverHandler}
                    onMouseLeave={clearHover}
                  >
                    <XAxis dataKey="date" {...axisProps} ticks={xTicks} />
                    <YAxis
                      domain={[
                        0,
                        (dataMax) =>
                          Math.min(100, Math.max(60, Math.ceil((Number(dataMax) || 60) / 10) * 10)),
                      ]}
                      {...axisProps}
                      width={36}
                    />
                    <Tooltip content={<CustomTooltip currSym={currSym} isUS={isUS} />} />
                    <ReferenceLine
                      y={25}
                      stroke="#f97316"
                      strokeDasharray="4 3"
                      label={{ value: '25', fill: '#f97316', fontSize: 9, position: 'insideTopRight' }}
                    />
                    <ReferenceLine
                      y={15}
                      stroke="#64748b"
                      strokeDasharray="4 3"
                      label={{ value: '15', fill: '#94a3b8', fontSize: 9, position: 'insideTopRight' }}
                    />
                    <Line
                      type="monotone"
                      dataKey="adx"
                      stroke="#a78bfa"
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                      name="ADX"
                    />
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
