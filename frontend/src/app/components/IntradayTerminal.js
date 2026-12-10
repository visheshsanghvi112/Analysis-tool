'use client';

import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import {
  Activity, ArrowUpRight, ArrowDownRight, RefreshCw, Layers,
  Compass, Calculator, ShieldAlert, Sparkles, Sliders, ChevronDown,
  Search, TrendingUp, TrendingDown, Target, Zap, Clock, ShieldCheck,
  BarChart2, Flame, Eye, ArrowRight, CheckCircle2, XCircle, AlertCircle, MinusCircle,
  Copy, Check, Scale, AlertTriangle, Play, HelpCircle,
  Volume2, VolumeX, Edit3, Trash2, Maximize2, Minimize2, Bell, BellOff,
  Star, Keyboard, X, Download, Filter, Plus, PieChart, Crosshair
} from 'lucide-react';
import InfoBadge from './InfoBadge';
import Header from './Header';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || (
  typeof window !== 'undefined' && (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://localhost:8000'
    : 'https://stock-analysis-backend-seven.vercel.app'
);

const QUICK_TICKERS = [
  { symbol: 'RELIANCE.NS',   name: 'Reliance Ind.', market: 'IN' },
  { symbol: 'TCS.NS',        name: 'TCS',           market: 'IN' },
  { symbol: 'HDFCBANK.NS',   name: 'HDFC Bank',     market: 'IN' },
  { symbol: 'INFY.NS',       name: 'Infosys',       market: 'IN' },
  { symbol: 'TATAMOTORS.NS', name: 'Tata Motors',   market: 'IN' },
  { symbol: 'SBIN.NS',       name: 'SBI',           market: 'IN' },
  { symbol: 'ICICIBANK.NS',  name: 'ICICI Bank',    market: 'IN' },
  { symbol: 'BHARTIARTL.NS', name: 'Airtel',        market: 'IN' },
  { symbol: 'BAJFINANCE.NS', name: 'Bajaj Finance', market: 'IN' },
  { symbol: 'MARUTI.NS',     name: 'Maruti Suzuki', market: 'IN' },
  { symbol: 'TATASTEEL.NS',  name: 'Tata Steel',    market: 'IN' },
  { symbol: 'SUNPHARMA.NS',  name: 'Sun Pharma',    market: 'IN' },
  { symbol: 'ADANIENT.NS',   name: 'Adani Ent',     market: 'IN' },
  { symbol: 'TITAN.NS',      name: 'Titan Co',      market: 'IN' },
  { symbol: 'SILVERBEES.NS', name: 'Silver ETF',    market: 'IN' },
  { symbol: 'GOLDBEES.NS',   name: 'Gold ETF',      market: 'IN' },
  { symbol: 'NVDA',          name: 'Nvidia Corp',   market: 'US' },
  { symbol: 'AAPL',          name: 'Apple Inc',     market: 'US' },
  { symbol: 'TSLA',          name: 'Tesla Inc',     market: 'US' },
  { symbol: 'MSFT',          name: 'Microsoft',     market: 'US' },
  { symbol: 'AMD',           name: 'AMD Inc',       market: 'US' },
  { symbol: 'AMZN',          name: 'Amazon',        market: 'US' },
  { symbol: 'SPY',           name: 'S&P 500 ETF',   market: 'US' },
  { symbol: 'QQQ',           name: 'Invesco QQQ',   market: 'US' },
];

const TIMEFRAMES = [
  { label: '1m', interval: '1m', period: '1d' },
  { label: '3m', interval: '3m', period: '1d' },
  { label: '5m', interval: '5m', period: '1d' },
  { label: '15m', interval: '15m', period: '5d' },
  { label: '30m', interval: '30m', period: '5d' },
  { label: '1h', interval: '1h', period: '5d' },
];

const SUB_CHARTS = [
  { id: 'volume', label: 'Volume (RVOL)' },
  { id: 'rsi', label: 'RSI (14)' },
  { id: 'cvd', label: 'CVD (Delta)' },
  { id: 'macd', label: 'MACD (12,26,9)' },
  { id: 'stoch', label: 'Stochastic (14,3,3)' },
  { id: 'atr', label: 'ATR (14)' },
];

const VIEW_PRESETS = [
  { id: 'all', label: '🎯 All Overlays' },
  { id: 'scalp', label: '⚡ Scalper HUD' },
  { id: 'breakout', label: '📐 Breakout & Pivots' },
  { id: 'clean', label: '🕯️ Clean Price' },
];

export default function IntradayTerminal() {
  const searchParams = useSearchParams();
  const urlTicker = searchParams ? searchParams.get('ticker') : null;

  // Primary symbol state
  const [ticker, setTicker] = useState(() => {
    if (urlTicker && urlTicker.trim()) return urlTicker.trim().toUpperCase();
    if (typeof window !== 'undefined') {
      const p = new URLSearchParams(window.location.search).get('ticker');
      if (p && p.trim()) return p.trim().toUpperCase();
    }
    return 'RELIANCE.NS';
  });

  const [searchInput, setSearchInput] = useState('');
  const [candleInterval, setCandleInterval] = useState('5m');
  const [period, setPeriod] = useState('1d');

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Market session clock & phase
  const [marketPulse, setMarketPulse] = useState(null);

  // Auto-refresh timer state
  const [autoRefreshSecs, setAutoRefreshSecs] = useState(30);
  const [refreshCountdown, setRefreshCountdown] = useState(30);
  const [isRefreshing, setIsRefreshing] = useState(false);

  // Audio Alerts
  const [soundAlerts, setSoundAlerts] = useState(false);

  // Chart Overlays
  const [showVWAP, setShowVWAP] = useState(true);
  const [showVWAPBands, setShowVWAPBands] = useState(true);
  const [showSupertrend, setShowSupertrend] = useState(true);
  const [showEMA, setShowEMA] = useState(true);
  const [showEMA200, setShowEMA200] = useState(false);
  const [showBollinger, setShowBollinger] = useState(false);
  const [showORB, setShowORB] = useState(true);
  const [showCamarilla, setShowCamarilla] = useState(false);
  const [showPDH, setShowPDH] = useState(true);
  const [showCPR, setShowCPR] = useState(true);
  const [showBracket, setShowBracket] = useState(true);
  const [candleMode, setCandleMode] = useState('regular'); // 'regular' | 'heikin_ashi'
  const [showOverlaysMenu, setShowOverlaysMenu] = useState(false);
  const [activePreset, setActivePreset] = useState('all');

  // Watchlist & Hotkeys
  const [pinnedTickers, setPinnedTickers] = useState([]);
  const [showHotkeysModal, setShowHotkeysModal] = useState(false);
  const searchInputRef = useRef(null);

  // Chart viewport slicing
  const [candleSlice, setCandleSlice] = useState('all'); // 'all' | '50' | '100'

  // Microstructure tabs
  const [sidebarTab, setSidebarTab] = useState('pivots'); // 'pivots' | 'signals' | 'flow' | 'options' | 'calc' | 'confluence' | 'log'

  // Sub-chart selector
  const [activeSubChart, setActiveSubChart] = useState('volume');

  // Hover inspection
  const [hoveredCandle, setHoveredCandle] = useState(null);
  const [hoveredX, setHoveredX] = useState(null);
  const [hoveredY, setHoveredY] = useState(null);
  const [fullscreenChart, setFullscreenChart] = useState(false);

  // Position Sizing Calculator state
  const [calcProduct, setCalcProduct] = useState('MIS'); // 'MIS' (5x leverage) | 'CNC' (1x)
  const [calcCapital, setCalcCapital] = useState(100000);
  const [calcRiskPct, setCalcRiskPct] = useState(1.0);
  const [calcEntry, setCalcEntry] = useState('');
  const [calcStop, setCalcStop] = useState('');

  // Trader's Scratchpad
  const [scratchpadOpen, setScratchpadOpen] = useState(false);
  const [notes, setNotes] = useState('');
  const [notesSaved, setNotesSaved] = useState(false);
  const [notesCopied, setNotesCopied] = useState(false);
  const [clearNotesConfirm, setClearNotesConfirm] = useState(false);

  // Price Flash indicator
  const [priceFlash, setPriceFlash] = useState(null); // 'up' | 'down' | null
  const prevPriceRef = useRef(null);

  // Price Alert notification
  const [alertPrice, setAlertPrice] = useState('');
  const [alertTriggered, setAlertTriggered] = useState(false);
  const [alertAbove, setAlertAbove] = useState(true);

  // Scanner & Radar state
  const [scannerMarket, setScannerMarket] = useState('IN');
  const [scannerFilter, setScannerFilter] = useState('ALL'); // 'ALL' | 'ORB' | 'RVOL' | 'GAINERS' | 'LOSERS'
  const [scannerData, setScannerData] = useState([]);
  const [scannerLoading, setScannerLoading] = useState(false);
  const [planCopied, setPlanCopied] = useState(false);

  // Options PCR & Block deals
  const [pcrData, setPcrData] = useState(null);
  const [pcrLoading, setPcrLoading] = useState(false);
  const [blockDeals, setBlockDeals] = useState(null);
  const [blockDealsLoading, setBlockDealsLoading] = useState(false);

  // Trade Log simulator
  const [tradeLog, setTradeLog] = useState([]);
  const [tradeLogOpen, setTradeLogOpen] = useState(false);
  const [newTrade, setNewTrade] = useState({
    direction: 'LONG',
    entry: '',
    exit: '',
    qty: '',
    notes: ''
  });

  const isUS = ticker && !ticker.endsWith('.NS') && !ticker.endsWith('.BO');
  const currSym = data?.currency_symbol || (isUS ? '$' : '₹');

  // Sync with URL query parameter
  const lastSyncedTickerRef = useRef(urlTicker ? urlTicker.trim().toUpperCase() : null);

  const changeTicker = useCallback((newSym) => {
    if (!newSym) return;
    const clean = newSym.trim().toUpperCase();
    if (clean === ticker) return;
    setTicker(clean);
    setSearchInput('');
    setHoveredCandle(null);
    setHoveredX(null);
    setHoveredY(null);
    setAlertTriggered(false);
    setCalcEntry('');
    setCalcStop('');
    prevPriceRef.current = null;

    if (typeof window !== 'undefined') {
      const currentUrl = new URL(window.location.href);
      currentUrl.searchParams.set('ticker', clean);
      window.history.replaceState({}, '', currentUrl.toString());
      lastSyncedTickerRef.current = clean;
    }
  }, [ticker]);

  useEffect(() => {
    if (!urlTicker) return;
    const clean = urlTicker.trim().toUpperCase();
    if (clean && clean !== lastSyncedTickerRef.current && clean !== ticker) {
      lastSyncedTickerRef.current = clean;
      setTicker(clean);
      setHoveredCandle(null);
      setHoveredX(null);
      setHoveredY(null);
      setAlertTriggered(false);
      setCalcEntry('');
      setCalcStop('');
      prevPriceRef.current = null;
    }
  }, [urlTicker, ticker]);

  // Load Scratchpad notes from localStorage
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const saved = localStorage.getItem('stockiq_intraday_notes_' + ticker);
    if (saved) {
      setNotes(saved);
    } else {
      setNotes('');
    }
  }, [ticker]);

  // Load Pinned Watchlist
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const saved = localStorage.getItem('stockiq_pinned_tickers');
    if (saved) {
      try {
        setPinnedTickers(JSON.parse(saved));
      } catch {
        setPinnedTickers(['RELIANCE.NS', 'HDFCBANK.NS', 'TCS.NS', 'INFY.NS', 'SILVERBEES.NS']);
      }
    } else {
      const defaults = ['RELIANCE.NS', 'HDFCBANK.NS', 'TCS.NS', 'INFY.NS', 'SILVERBEES.NS'];
      setPinnedTickers(defaults);
      localStorage.setItem('stockiq_pinned_tickers', JSON.stringify(defaults));
    }
  }, []);

  const togglePinTicker = useCallback((sym) => {
    const target = (sym || ticker).toUpperCase();
    setPinnedTickers((prev) => {
      const exists = prev.includes(target);
      const updated = exists ? prev.filter(t => t !== target) : [...prev, target];
      if (typeof window !== 'undefined') {
        localStorage.setItem('stockiq_pinned_tickers', JSON.stringify(updated));
      }
      return updated;
    });
  }, [ticker]);

  // Notes auto-save
  const handleNotesChange = (e) => {
    const val = e.target.value;
    setNotes(val);
    setNotesSaved(false);
    if (typeof window !== 'undefined') {
      localStorage.setItem('stockiq_intraday_notes_' + ticker, val);
      setNotesSaved(true);
      setTimeout(() => setNotesSaved(false), 2000);
    }
  };

  const addTimestampToNotes = () => {
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const insertion = notes ? `\n[${timeStr}] ` : `[${timeStr}] `;
    const updated = notes + insertion;
    setNotes(updated);
    if (typeof window !== 'undefined') {
      localStorage.setItem('stockiq_intraday_notes_' + ticker, updated);
      setNotesSaved(true);
      setTimeout(() => setNotesSaved(false), 2000);
    }
  };

  const addTemplateTag = (tag) => {
    const updated = notes ? `${notes} ${tag} ` : `${tag} `;
    setNotes(updated);
    if (typeof window !== 'undefined') {
      localStorage.setItem('stockiq_intraday_notes_' + ticker, updated);
      setNotesSaved(true);
      setTimeout(() => setNotesSaved(false), 2000);
    }
  };

  // Audio Context synthesis
  const audioCtxRef = useRef(null);
  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current && typeof window !== 'undefined') {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        audioCtxRef.current = new AudioCtx();
      }
    }
    if (audioCtxRef.current && audioCtxRef.current.state === 'suspended') {
      audioCtxRef.current.resume().catch(() => {});
    }
    return audioCtxRef.current;
  }, []);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        audioCtxRef.current.close().catch(() => {});
      }
    };
  }, []);

  const playChime = useCallback((type = 'notification') => {
    if (!soundAlerts) return;
    try {
      const ctx = getAudioContext();
      if (!ctx) return;
      const now = ctx.currentTime;
      if (type === 'breakout') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.setValueAtTime(587.33, now); // D5
        osc.frequency.setValueAtTime(880, now + 0.1); // A5
        gain.gain.setValueAtTime(0.12, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
        osc.start(now);
        osc.stop(now + 0.35);
      } else if (type === 'alert') {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.setValueAtTime(987.77, now); // B5
        osc.frequency.setValueAtTime(1318.51, now + 0.12); // E6
        gain.gain.setValueAtTime(0.15, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.4);
        osc.start(now);
        osc.stop(now + 0.4);
      } else {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.setValueAtTime(659.25, now); // E5
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
        osc.start(now);
        osc.stop(now + 0.2);
      }
    } catch {
      // Audio autoplay policy catch
    }
  }, [soundAlerts, getAudioContext]);

  const calcEntryRef = useRef(calcEntry);
  const alertConfigRef = useRef({ alertPrice, alertTriggered, alertAbove });
  const fetchAbortRef = useRef(null);

  useEffect(() => {
    calcEntryRef.current = calcEntry;
  }, [calcEntry]);

  useEffect(() => {
    alertConfigRef.current = { alertPrice, alertTriggered, alertAbove };
  }, [alertPrice, alertTriggered, alertAbove]);

  // Main Data Fetcher
  const fetchData = useCallback(async (isSilent = false) => {
    if (fetchAbortRef.current) {
      fetchAbortRef.current.abort();
    }
    const controller = new AbortController();
    fetchAbortRef.current = controller;

    if (!isSilent) setLoading(true);
    setError(null);
    try {
      setIsRefreshing(true);
      const res = await fetch(
        `${API_BASE_URL}/api/intraday/analysis?ticker=${encodeURIComponent(ticker)}&interval=${candleInterval}&period=${period}`,
        { signal: controller.signal }
      );
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Failed to fetch intraday data (${res.status})`);
      }
      const json = await res.json();
      if (controller.signal.aborted) return;
      setData(json);

      // Populate default entry/stop for calculator if empty
      if (!calcEntryRef.current && json.current_price) {
        setCalcEntry(json.current_price.toString());
        const defaultStop = json.supertrend && json.supertrend !== json.current_price
          ? json.supertrend.toString()
          : (json.current_price * 0.99).toFixed(2);
        setCalcStop(defaultStop);
      }

      // Check alert trigger
      const { alertPrice: apStr, alertTriggered: isTrig, alertAbove: isAbove } = alertConfigRef.current;
      if (apStr && !isTrig && json.current_price) {
        const ap = parseFloat(apStr);
        if (isAbove && json.current_price >= ap) {
          setAlertTriggered(true);
          playChime('alert');
        } else if (!isAbove && json.current_price <= ap) {
          setAlertTriggered(true);
          playChime('alert');
        }
      }
    } catch (err) {
      if (err.name === 'AbortError') return;
      setError(err.message || 'Error loading intraday stream');
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
        setIsRefreshing(false);
      }
    }
  }, [ticker, candleInterval, period, playChime]);

  // Export CSV
  const handleExportIntradayCSV = useCallback(() => {
    if (!data?.candles?.length) return;
    const cleanTicker = (ticker || 'INTRADAY').replace(/[^a-zA-Z0-9_-]/g, '_');
    const headers = [
      'Time', 'Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume',
      'VWAP', 'UpperBand2', 'LowerBand2', 'Supertrend', 'SupertrendDir',
      'EMA9', 'EMA21', 'EMA200', 'RSI', 'MACD', 'MACD_Signal', 'Stoch_K', 'Stoch_D', 'ATR'
    ];
    const rows = data.candles.map(c => [
      c.time || '', c.timestamp || '', c.open || '', c.high || '', c.low || '', c.close || '', c.volume || '',
      c.vwap || '', c.upper_band_2 || '', c.lower_band_2 || '', c.supertrend || '', c.supertrend_dir || '',
      c.ema9 || '', c.ema21 || '', c.ema200 || '', c.rsi || '', c.macd || '', c.macd_signal || '',
      c.stoch_k || '', c.stoch_d || '', c.atr || ''
    ]);
    const csvContent = [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `${cleanTicker}_intraday_${candleInterval}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [data, ticker, candleInterval]);

  // View Preset Handler
  const applyViewPreset = (presetId) => {
    setActivePreset(presetId);
    if (presetId === 'all') {
      setShowVWAP(true);
      setShowVWAPBands(true);
      setShowSupertrend(true);
      setShowEMA(true);
      setShowEMA200(true);
      setShowCPR(true);
      setShowCamarilla(true);
      setShowORB(true);
      setShowPDH(true);
      setShowBollinger(true);
      setShowBracket(true);
    } else if (presetId === 'scalp') {
      setShowVWAP(true);
      setShowVWAPBands(true);
      setShowSupertrend(true);
      setShowEMA(true);
      setShowEMA200(false);
      setShowCPR(false);
      setShowCamarilla(false);
      setShowORB(false);
      setShowPDH(false);
      setShowBollinger(false);
      setShowBracket(true);
    } else if (presetId === 'breakout') {
      setShowVWAP(true);
      setShowVWAPBands(false);
      setShowSupertrend(false);
      setShowEMA(false);
      setShowEMA200(true);
      setShowCPR(true);
      setShowCamarilla(true);
      setShowORB(true);
      setShowPDH(true);
      setShowBollinger(false);
      setShowBracket(true);
    } else if (presetId === 'clean') {
      setShowVWAP(false);
      setShowVWAPBands(false);
      setShowSupertrend(false);
      setShowEMA(false);
      setShowEMA200(false);
      setShowCPR(false);
      setShowCamarilla(false);
      setShowORB(false);
      setShowPDH(false);
      setShowBollinger(false);
      setShowBracket(false);
    }
  };

  const handleCopyPlan = useCallback(() => {
    if (!data?.battle_plan?.formatted_card) return;
    navigator.clipboard.writeText(data.battle_plan.formatted_card);
    setPlanCopied(true);
    setTimeout(() => setPlanCopied(false), 2000);
  }, [data]);

  // Keyboard hotkeys
  useEffect(() => {
    const handleKeyDown = (e) => {
      const tag = document.activeElement?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea') return;

      if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
        e.preventDefault();
        setShowHotkeysModal(prev => !prev);
      } else if (e.key === 'k' && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === 'Escape') {
        setShowHotkeysModal(false);
        setShowOverlaysMenu(false);
        setTradeLogOpen(false);
      } else if (e.key === 'j' || e.key === 'J') {
        setScratchpadOpen(prev => !prev);
      } else if (e.key === 'c' || e.key === 'C') {
        handleCopyPlan();
      } else if (e.key === 'p' || e.key === 'P') {
        setShowBracket(prev => !prev);
      } else if (e.key === 'b' || e.key === 'B') {
        setSidebarTab('calc');
      } else if (e.key === 't' || e.key === 'T') {
        const order = ['1m', '3m', '5m', '15m', '30m', '1h'];
        const nextIdx = (order.indexOf(candleInterval) + 1) % order.length;
        const nextTf = TIMEFRAMES.find(t => t.interval === order[nextIdx]);
        if (nextTf) {
          setCandleInterval(nextTf.interval);
          setPeriod(nextTf.period);
        }
      } else if (e.key === '1') setActiveSubChart('volume');
      else if (e.key === '2') setActiveSubChart('rsi');
      else if (e.key === '3') setActiveSubChart('cvd');
      else if (e.key === '4') setActiveSubChart('macd');
      else if (e.key === '5') setActiveSubChart('stoch');
      else if (e.key === '6') setActiveSubChart('atr');
      else if (e.key === ' ') {
        e.preventDefault();
        setAutoRefreshSecs(prev => prev === 0 ? 30 : 0);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [candleInterval, handleCopyPlan]);

  // Audio Alert trigger on trap or breakout
  useEffect(() => {
    if (!data) return;
    const trap = data.trap_detection || data.trap_alert;
    if (trap && trap.status !== 'NONE') {
      playChime('alert');
    }
  }, [data, playChime]);

  // Price Flash tracking
  useEffect(() => {
    if (!data?.current_price) return;
    const prev = prevPriceRef.current;
    prevPriceRef.current = data.current_price;
    if (prev !== null && prev !== data.current_price) {
      setPriceFlash(data.current_price > prev ? 'up' : 'down');
      const t = setTimeout(() => setPriceFlash(null), 800);
      return () => clearTimeout(t);
    }
  }, [data?.current_price]);

  // Initial Fetch & Parameter Effect
  useEffect(() => {
    fetchData();
    return () => {
      if (fetchAbortRef.current) fetchAbortRef.current.abort();
    };
  }, [fetchData]);

  // Auto-refresh countdown
  useEffect(() => {
    if (autoRefreshSecs === 0) return;
    const initTimer = setTimeout(() => setRefreshCountdown(autoRefreshSecs), 0);
    const timer = setInterval(() => {
      setRefreshCountdown((prev) => (prev <= 1 ? autoRefreshSecs : prev - 1));
    }, 1000);
    const refreshTimer = setInterval(() => {
      fetchData(true);
    }, autoRefreshSecs * 1000);
    return () => {
      clearTimeout(initTimer);
      clearInterval(timer);
      clearInterval(refreshTimer);
    };
  }, [autoRefreshSecs, fetchData]);

  // Market pulse background fetch
  const fetchPulse = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/intraday/market-pulse?market=${scannerMarket}`);
      if (res.ok) {
        const json = await res.json();
        setMarketPulse(json);
      }
    } catch {
      // Background non-fatal
    }
  }, [scannerMarket]);

  useEffect(() => {
    fetchPulse();
    const intervalId = setInterval(fetchPulse, 30000);
    return () => clearInterval(intervalId);
  }, [fetchPulse]);

  // Scanner background fetch
  const fetchScanner = useCallback(async () => {
    setScannerLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/intraday/scanner?market=${scannerMarket}`);
      if (res.ok) {
        const json = await res.json();
        setScannerData(json.results || json.opportunities || []);
      }
    } catch {
      // Non-fatal
    } finally {
      setScannerLoading(false);
    }
  }, [scannerMarket]);

  useEffect(() => {
    fetchScanner();
  }, [fetchScanner]);

  // Options PCR fetch
  const fetchPCR = useCallback(async () => {
    setPcrLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/intraday/options-pcr?ticker=${encodeURIComponent(ticker)}`);
      if (res.ok) {
        const json = await res.json();
        setPcrData(json);
      }
    } catch {
      // Non-fatal
    } finally {
      setPcrLoading(false);
    }
  }, [ticker]);

  useEffect(() => {
    fetchPCR();
    const id = setInterval(fetchPCR, 300000);
    return () => clearInterval(id);
  }, [fetchPCR]);

  // Block Deals fetch
  const fetchBlockDeals = useCallback(async () => {
    setBlockDealsLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/intraday/block-deals`);
      if (res.ok) {
        const json = await res.json();
        setBlockDeals(json);
      }
    } catch {
      // Non-fatal
    } finally {
      setBlockDealsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchBlockDeals();
    const id = setInterval(fetchBlockDeals, 300000);
    return () => clearInterval(id);
  }, [fetchBlockDeals]);

  // Trade Log localStorage
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const saved = localStorage.getItem('stockiq_trade_log');
    if (saved) {
      try {
        setTradeLog(JSON.parse(saved));
      } catch {}
    }
  }, []);

  const addTradeEntry = () => {
    const entry = parseFloat(newTrade.entry) || 0;
    const exit = parseFloat(newTrade.exit) || 0;
    const qty = parseInt(newTrade.qty) || 0;
    if (!entry || !qty) return;

    const pnlPerShare = newTrade.direction === 'LONG' ? (exit - entry) : (entry - exit);
    const grossPnl = exit > 0 ? Math.round(pnlPerShare * qty * 100) / 100 : null;
    const status = exit > 0 ? (grossPnl >= 0 ? 'WIN' : 'LOSS') : 'OPEN';

    const trade = {
      id: Date.now(),
      ticker: ticker.split('.')[0],
      direction: newTrade.direction,
      entry,
      exit: exit || null,
      qty,
      grossPnl,
      status,
      notes: newTrade.notes,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      date: new Date().toLocaleDateString()
    };

    const updated = [trade, ...tradeLog].slice(0, 50);
    setTradeLog(updated);
    if (typeof window !== 'undefined') {
      localStorage.setItem('stockiq_trade_log', JSON.stringify(updated));
    }
    setNewTrade({ direction: 'LONG', entry: '', exit: '', qty: '', notes: '' });
  };

  const removeTrade = (id) => {
    const updated = tradeLog.filter(t => t.id !== id);
    setTradeLog(updated);
    if (typeof window !== 'undefined') {
      localStorage.setItem('stockiq_trade_log', JSON.stringify(updated));
    }
  };

  const exportTradeLogCSV = () => {
    if (!tradeLog.length) return;
    const headers = ['Date', 'Time', 'Ticker', 'Direction', 'Entry', 'Exit', 'Qty', 'Gross_PnL', 'Status', 'Notes'];
    const rows = tradeLog.map(t => [
      t.date || '',
      t.timestamp || '',
      t.ticker || '',
      t.direction || '',
      t.entry || '',
      t.exit || '',
      t.qty || '',
      t.grossPnl || '',
      t.status || '',
      `"${(t.notes || '').replace(/"/g, '""')}"`
    ]);
    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `trade_journal_${new Date().toISOString().slice(0,10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const exportBlockDealsCSV = () => {
    const deals = [
      ...(blockDeals?.large_deals || []),
      ...(blockDeals?.block_deals || []),
      ...(blockDeals?.bulk_deals || [])
    ];
    if (!deals.length) return;

    const headers = ['Symbol', 'Deal_Type', 'Trade_Type', 'Client', 'Quantity', 'Price'];
    const rows = deals.map(d => [
      d.symbol || d.ticker || '',
      d.deal_type || '',
      d.trade_type || '',
      `"${(d.client || d.client_name || '').replace(/"/g, '""')}"`,
      d.quantity || '',
      d.price ?? d.avg_price ?? ''
    ]);

    const csvContent = [headers.join(','), ...rows.map(r => r.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `nse_block_deals_${new Date().toISOString().slice(0,10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // Comprehensive Sizing & Indian Regulatory Brokerage / STT / GST Math
  const sizingResults = useMemo(() => {
    const entry = parseFloat(calcEntry) || 0;
    const stop = parseFloat(calcStop) || 0;
    const capital = parseFloat(calcCapital) || 0;
    const riskPct = parseFloat(calcRiskPct) || 1.0;
    const leverage = calcProduct === 'MIS' ? 5 : 1;

    if (!entry || !stop || entry <= 0 || stop <= 0 || capital <= 0 || entry === stop) {
      return null;
    }

    const isLong = entry > stop;
    const riskPerShare = Math.abs(entry - stop);
    const maxRiskAmount = (capital * riskPct) / 100.0;
    const sharesByRisk = Math.floor(maxRiskAmount / riskPerShare);

    const maxLeveragedCapital = capital * leverage;
    const sharesByCapital = Math.floor(maxLeveragedCapital / entry);

    const exactShares = Math.max(1, Math.min(sharesByRisk, sharesByCapital));
    const effectiveExposure = exactShares * entry;
    const marginRequired = effectiveExposure / leverage;
    const actualRiskAmount = exactShares * riskPerShare;

    // Multi-tier Targets
    const t1Dist = riskPerShare * 1.5;
    const t2Dist = riskPerShare * 2.5;
    const t3Dist = riskPerShare * 3.5;

    const target1 = isLong ? entry + t1Dist : entry - t1Dist;
    const target2 = isLong ? entry + t2Dist : entry - t2Dist;
    const target3 = isLong ? entry + t3Dist : entry - t3Dist;

    // Indian Regulatory Frictions (Zerodha/Groww Standard)
    const buyTurnover = entry * exactShares;
    const sellTurnover = target1 * exactShares;
    const totalTurnover = buyTurnover + sellTurnover;

    // Brokerage: ₹20 per executed order or 0.03%, whichever is lower (for MIS); ₹0 for CNC delivery
    const brokerageBuy = calcProduct === 'MIS' ? Math.min(20.0, buyTurnover * 0.0003) : 0;
    const brokerageSell = calcProduct === 'MIS' ? Math.min(20.0, sellTurnover * 0.0003) : 0;
    const brokerageTotal = brokerageBuy + brokerageSell;

    // STT/CTT: 0.025% on sell side for equity intraday; 0.1% on buy & sell for CNC
    const stt = calcProduct === 'MIS' ? 0.00025 * sellTurnover : 0.001 * totalTurnover;

    // Exchange txn charges (NSE: 0.00297%)
    const exchangeTxn = 0.0000297 * totalTurnover;

    // SEBI Turnover charges (₹10 / crore = 0.0001%)
    const sebi = 0.000001 * totalTurnover;

    // Stamp duty (0.003% on buy side for equity delivery, 0.002% on MIS buy)
    const stampDuty = (calcProduct === 'MIS' ? 0.00002 : 0.00003) * buyTurnover;

    // GST: 18% on (Brokerage + Exchange Txn + SEBI)
    const gst = 0.18 * (brokerageTotal + exchangeTxn + sebi);

    const totalCharges = brokerageTotal + stt + exchangeTxn + sebi + stampDuty + gst;

    const breakevenMovePts = Math.round((totalCharges / exactShares) * 100) / 100;
    const breakevenMovePct = Math.round(((breakevenMovePts / entry) * 100) * 1000) / 1000;

    const grossT1 = Math.round(exactShares * t1Dist);
    const grossT2 = Math.round(exactShares * t2Dist);
    const grossT3 = Math.round(exactShares * t3Dist);

    const netT1 = Math.round(grossT1 - totalCharges);
    const netT2 = Math.round(grossT2 - totalCharges);
    const netT3 = Math.round(grossT3 - totalCharges);
    const netLossAtStop = Math.round(-(actualRiskAmount + totalCharges));

    return {
      isLong,
      riskPerShare: riskPerShare.toFixed(2),
      shares: exactShares,
      effectiveExposure: Math.round(effectiveExposure),
      marginRequired: Math.round(marginRequired),
      actualRiskAmount: Math.round(actualRiskAmount),
      target1: target1.toFixed(2),
      target2: target2.toFixed(2),
      target3: target3.toFixed(2),
      grossT1, grossT2, grossT3,
      netT1, netT2, netT3,
      netLossAtStop,
      brokerageTotal: Math.round(brokerageTotal * 100) / 100,
      stt: Math.round(stt * 100) / 100,
      exchangeTxn: Math.round(exchangeTxn * 100) / 100,
      sebi: Math.round(sebi * 100) / 100,
      stampDuty: Math.round(stampDuty * 100) / 100,
      gst: Math.round(gst * 100) / 100,
      totalCharges: Math.round(totalCharges * 100) / 100,
      breakevenMovePts,
      breakevenMovePct,
    };
  }, [calcEntry, calcStop, calcCapital, calcRiskPct, calcProduct]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    if (!searchInput.trim()) return;
    changeTicker(searchInput.trim().toUpperCase());
  };

  // Sliced candles for chart
  const rawCandles = data?.candles || [];
  const slicedCandles = useMemo(() => {
    if (candleSlice === '50') return rawCandles.slice(-50);
    if (candleSlice === '100') return rawCandles.slice(-100);
    return rawCandles;
  }, [rawCandles, candleSlice]);

  // Compute Heikin-Ashi if enabled
  const candles = useMemo(() => {
    if (candleMode !== 'heikin_ashi' || !slicedCandles.length) return slicedCandles;
    let prevHaOpen = slicedCandles[0].open;
    let prevHaClose = slicedCandles[0].close;

    return slicedCandles.map((c, idx) => {
      const haClose = (c.open + c.high + c.low + c.close) / 4;
      const haOpen = idx === 0 ? (c.open + c.close) / 2 : (prevHaOpen + prevHaClose) / 2;
      const haHigh = Math.max(c.high, haOpen, haClose);
      const haLow = Math.min(c.low, haOpen, haClose);
      prevHaOpen = haOpen;
      prevHaClose = haClose;
      return {
        ...c,
        open: haOpen,
        high: haHigh,
        low: haLow,
        close: haClose,
        isHeikinAshi: true
      };
    });
  }, [slicedCandles, candleMode]);

  // Geometry calculations for Candlestick SVG canvas
  const chartHeight = 360;
  const chartWidth = 720;
  const padding = { top: 22, right: 68, bottom: 36, left: 10 };

  const { priceMin, priceMax, xScale, yScale, candleWidth } = useMemo(() => {
    if (!candles.length) {
      return { priceMin: 0, priceMax: 1, xScale: () => 0, yScale: () => 0, candleWidth: 5 };
    }
    let min = Infinity;
    let max = -Infinity;

    candles.forEach(c => {
      if (c.low > 0 && c.low < min) min = c.low;
      if (c.high > 0 && c.high > max) max = c.high;
      if (showVWAPBands) {
        if (c.lower_band_2 > 0 && c.lower_band_2 < min) min = c.lower_band_2;
        if (c.upper_band_2 > 0 && c.upper_band_2 > max) max = c.upper_band_2;
      }
      if (showSupertrend && c.supertrend > 0) {
        if (c.supertrend < min) min = c.supertrend;
        if (c.supertrend > max) max = c.supertrend;
      }
      if (showEMA200 && c.ema200 > 0) {
        if (c.ema200 < min) min = c.ema200;
        if (c.ema200 > max) max = c.ema200;
      }
      if (showBollinger) {
        if (c.bb_lower > 0 && c.bb_lower < min) min = c.bb_lower;
        if (c.bb_upper > 0 && c.bb_upper > max) max = c.bb_upper;
      }
    });

    if (data?.current_price > 0) {
      if (data.current_price < min) min = data.current_price;
      if (data.current_price > max) max = data.current_price;
    }

    if (showPDH && data?.pivots?.daily_levels) {
      const { pdh, pdl } = data.pivots.daily_levels;
      if (pdh > 0 && pdh > max) max = pdh;
      if (pdl > 0 && pdl < min) min = pdl;
    }

    if (showORB && data?.orb) {
      const { high_15m, low_15m } = data.orb;
      if (high_15m > 0 && high_15m > max) max = high_15m;
      if (low_15m > 0 && low_15m < min) min = low_15m;
    }

    if (showCamarilla && data?.pivots?.camarilla) {
      const { h4, l4 } = data.pivots.camarilla;
      if (h4 > 0 && h4 > max) max = h4;
      if (l4 > 0 && l4 < min) min = l4;
    }

    if (showCPR && data?.pivots?.cpr) {
      const { tc, bc, pivot } = data.pivots.cpr;
      if (tc > 0 && tc > max) max = tc;
      if (bc > 0 && bc < min) min = bc;
      if (pivot > 0 && pivot > max) max = pivot;
      if (pivot > 0 && pivot < min) min = pivot;
    }

    if (showBracket && data?.battle_plan?.entry_price) {
      const bp = data.battle_plan;
      if (bp.target_2 && bp.target_2 > max) max = bp.target_2;
      if (bp.stop_loss && bp.stop_loss < min) min = bp.stop_loss;
    }

    if (alertPrice) {
      const ap = parseFloat(alertPrice);
      if (!isNaN(ap) && ap > 0) {
        if (ap > max) max = ap;
        if (ap < min) min = ap;
      }
    }

    if (!isFinite(min) || !isFinite(max) || min <= 0) {
      min = candles[0]?.open || 100;
      max = min * 1.05;
    }

    const buffer = (max - min) * 0.05 || 1;
    min -= buffer;
    max += buffer;

    const innerW = chartWidth - padding.left - padding.right;
    const innerH = chartHeight - padding.top - padding.bottom;

    const xs = (idx) => padding.left + (idx / Math.max(candles.length - 1, 1)) * innerW;
    const ys = (val) => padding.top + innerH - ((val - min) / Math.max(max - min, 1e-6)) * innerH;
    const cw = Math.max(2, Math.min(22, (innerW / candles.length) * 0.7));

    return { priceMin: min, priceMax: max, xScale: xs, yScale: ys, candleWidth: cw };
  }, [candles, showVWAPBands, showSupertrend, showPDH, showORB, showCamarilla, showCPR, showBollinger, showBracket, showEMA200, data, alertPrice]);

  // Touch and Mouse handlers for chart inspection
  const handleChartTouch = useCallback((e) => {
    if (!candles.length) return;
    const touch = e.touches[0];
    const rect = e.currentTarget.getBoundingClientRect();
    const currentX = ((touch.clientX - rect.left) / rect.width) * chartWidth;
    const currentY = ((touch.clientY - rect.top) / rect.height) * chartHeight;
    setHoveredX(currentX);
    setHoveredY(currentY);

    const innerW = chartWidth - padding.left - padding.right;
    const relX = currentX - padding.left;
    const candleIdx = Math.round((relX / Math.max(innerW, 1)) * (candles.length - 1));
    if (candleIdx >= 0 && candleIdx < candles.length) {
      setHoveredCandle(candles[candleIdx]);
    }
  }, [candles]);

  const handleSubChartTouch = useCallback((e) => {
    if (!candles.length) return;
    const touch = e.touches[0];
    const rect = e.currentTarget.getBoundingClientRect();
    const currentX = ((touch.clientX - rect.left) / rect.width) * chartWidth;
    setHoveredX(currentX);

    const innerW = chartWidth - padding.left - padding.right;
    const relX = currentX - padding.left;
    const candleIdx = Math.round((relX / Math.max(innerW, 1)) * (candles.length - 1));
    if (candleIdx >= 0 && candleIdx < candles.length) {
      setHoveredCandle(candles[candleIdx]);
    }
  }, [candles]);

  const handleChartTouchEnd = useCallback(() => {
    setHoveredCandle(null);
    setHoveredX(null);
    setHoveredY(null);
  }, []);

  // Filtered radar scanner items
  const filteredScannerData = useMemo(() => {
    if (!scannerData.length) return [];
    if (scannerFilter === 'ORB') {
      return scannerData.filter(i => i.orb_status === 'BREAKOUT' || i.orb_status === 'BREAKDOWN');
    }
    if (scannerFilter === 'RVOL') {
      return scannerData.filter(i => (i.rvol || 0) >= 1.5);
    }
    if (scannerFilter === 'GAINERS') {
      return scannerData.filter(i => (i.change_pct || 0) > 0);
    }
    if (scannerFilter === 'LOSERS') {
      return scannerData.filter(i => (i.change_pct || 0) < 0);
    }
    return scannerData;
  }, [scannerData, scannerFilter]);

  return (
    <div className="min-h-screen bg-[#06080d] text-slate-100 font-sans flex flex-col justify-between selection:bg-cyan-500/20 selection:text-cyan-200">
      <div>
        <Header
          currentTicker={ticker}
          onTickerSelect={(sym) => {
            if (!sym) return;
            changeTicker(sym);
          }}
        />

        <main className="w-full max-w-[1600px] mx-auto p-3 sm:p-5 lg:p-6 space-y-4 sm:space-y-5">

          {/* ── REAL-TIME MARKET SESSION CLOCK & PHASE BANNER ── */}
          {marketPulse && (
            <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-4 backdrop-blur-md shadow-lg shadow-black/40 space-y-3">
              <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-3 w-full">
                <div className="flex items-center gap-3">
                  <div className={`p-2.5 rounded-xl flex items-center justify-center shrink-0 border ${
                    marketPulse.is_open 
                      ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/25' 
                      : 'bg-amber-500/10 text-amber-400 border-amber-500/25'
                  }`}>
                    <Clock className="w-4 h-4 animate-pulse" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                        {marketPulse.market === 'IN' ? 'Dalal Street Session' : 'Wall Street Session'} ({marketPulse.local_time})
                      </span>
                      <span className={`px-2 py-0.5 text-[10px] font-mono font-bold rounded-full uppercase border ${
                        marketPulse.is_open 
                          ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' 
                          : 'bg-slate-800/80 text-slate-400 border-slate-700'
                      }`}>
                        {marketPulse.is_open ? 'LIVE SESSION' : 'CLOSED'}
                      </span>
                      <InfoBadge infoKey="session_phase_clock" />
                    </div>
                    <p className="text-xs font-semibold text-slate-200 mt-0.5 flex items-center gap-1.5 flex-wrap">
                      <span className="text-white font-bold">{marketPulse.phase_name}</span>
                      <span className="text-slate-600">—</span>
                      <span className="text-slate-400 font-normal">{marketPulse.directive}</span>
                    </p>
                  </div>
                </div>

                {/* Benchmark Indices Pills */}
                <div className="flex items-center gap-2 overflow-x-auto w-full md:w-auto pb-1 md:pb-0 scrollbar-none shrink-0">
                  {marketPulse.indices?.map((idx) => {
                    const isVix = Boolean(idx?.name && String(idx.name).toUpperCase().includes('VIX'));
                    const isBull = isVix ? idx.change_pct <= 0 : idx.change_pct >= 0;
                    return (
                      <div
                        key={idx.symbol || idx.name}
                        className="px-3 py-1.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center gap-2 text-xs font-mono shrink-0 shadow-sm"
                      >
                        <span className="text-slate-400 font-sans font-bold">{idx.name}</span>
                        <span className="text-white font-bold tabular-nums">{idx.price?.toLocaleString()}</span>
                        <span className={`flex items-center text-[10px] font-bold tabular-nums ${isBull ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {idx.change_pct >= 0 ? '+' : ''}{idx.change_pct}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Session Auto Square-Off & Market Breadth */}
              {(marketPulse.advance_decline || marketPulse.mins_to_mis_squareoff != null || marketPulse.mins_to_close != null) && (
                <div className="pt-2 border-t border-white/[0.06] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs font-mono">
                  {marketPulse.advance_decline ? (
                    <div className="flex items-center gap-4">
                      <span className="text-slate-400">
                        Market Breadth:{' '}
                        <strong className="text-emerald-400">{marketPulse.advance_decline.advances} Adv</strong> /{' '}
                        <strong className="text-rose-400">{marketPulse.advance_decline.declines} Dec</strong>{' '}
                        ({marketPulse.advance_decline.ratio}×)
                      </span>
                      <span className="text-slate-500 text-[11px] font-sans">
                        {marketPulse.advance_decline.ratio > 1.2 ? '🟢 Strong Bullish Breadth' : marketPulse.advance_decline.ratio < 0.8 ? '🔴 Heavy Selloff Breadth' : '🟡 Balanced Breadth'}
                      </span>
                    </div>
                  ) : (
                    <div className="text-[11px] text-slate-400">
                      VIX Regime: <strong className="text-white">{marketPulse.vix?.regime || 'NORMAL'}</strong> ({marketPulse.vix?.value ?? '—'})
                    </div>
                  )}
                  {(marketPulse.mins_to_mis_squareoff ?? marketPulse.mins_to_close) != null && (
                    <span className="text-[11px] text-slate-400">
                      Auto Square-Off in: <strong className="text-cyan-300 font-bold">{marketPulse.mins_to_mis_squareoff ?? marketPulse.mins_to_close} mins</strong>
                    </span>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ── TOP TERMINAL BAR & CONTROLS ── */}
          <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3 bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-4 backdrop-blur-md shadow-lg shadow-black/30">
            {/* Search & Ticker Command */}
            <form onSubmit={handleSearchSubmit} className="relative flex-1 max-w-md">
              <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
              <input
                ref={searchInputRef}
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Jump to Ticker (e.g. RELIANCE, TCS, SILVERBEES, NVDA) ⌘K"
                className="w-full pl-10 pr-10 py-2 bg-[#070a10] border border-white/[0.08] focus:border-cyan-500/50 rounded-xl text-xs sm:text-sm font-mono text-white placeholder-slate-500 focus:outline-none focus:ring-1 focus:ring-cyan-500/50 transition"
              />
              {searchInput && (
                <button
                  type="button"
                  onClick={() => setSearchInput('')}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </form>

            {/* Quick Controls Ribbon */}
            <div className="flex items-center gap-2 overflow-x-auto pb-1 lg:pb-0 scrollbar-none flex-wrap sm:flex-nowrap">
              {/* Market Switcher */}
              <div className="flex items-center bg-[#070a10] p-1 rounded-xl border border-white/[0.08]">
                <button
                  onClick={() => setScannerMarket('IN')}
                  className={`px-2.5 py-1 rounded-lg text-xs font-bold transition flex items-center gap-1.5 ${
                    scannerMarket === 'IN'
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span>🇮🇳</span>
                  <span>NSE</span>
                </button>
                <button
                  onClick={() => setScannerMarket('US')}
                  className={`px-2.5 py-1 rounded-lg text-xs font-bold transition flex items-center gap-1.5 ${
                    scannerMarket === 'US'
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span>🇺🇸</span>
                  <span>US</span>
                </button>
              </div>

              {/* Auto-Refresh Control */}
              <div className="flex items-center bg-[#070a10] p-1 rounded-xl border border-white/[0.08] text-xs font-mono">
                <button
                  onClick={() => setAutoRefreshSecs(prev => prev === 0 ? 30 : 0)}
                  className={`px-2.5 py-1 rounded-lg font-bold transition flex items-center gap-1.5 ${
                    autoRefreshSecs > 0
                      ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                      : 'bg-slate-800 text-slate-400 border border-slate-700'
                  }`}
                  title="Toggle 30s auto-refresh interval"
                >
                  <span className={`w-1.5 h-1.5 rounded-full ${autoRefreshSecs > 0 ? 'bg-emerald-400 animate-pulse' : 'bg-slate-500'}`} />
                  <span>{autoRefreshSecs > 0 ? `${refreshCountdown}s` : 'PAUSED'}</span>
                </button>
                <button
                  onClick={() => fetchData(false)}
                  disabled={isRefreshing}
                  className="p-1.5 hover:text-cyan-400 text-slate-400 rounded-lg transition disabled:opacity-50"
                  title="Force instant refresh"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isRefreshing ? 'animate-spin text-cyan-400' : ''}`} />
                </button>
              </div>

              {/* Audio Alerts */}
              <button
                onClick={() => setSoundAlerts(prev => !prev)}
                className={`p-2 rounded-xl border transition ${
                  soundAlerts
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40 shadow-sm shadow-cyan-500/20'
                    : 'bg-[#070a10] text-slate-400 border-white/[0.08] hover:text-slate-200'
                }`}
                title={soundAlerts ? 'Sound Alerts: ENABLED (Click to mute)' : 'Sound Alerts: MUTED (Click to enable)'}
              >
                {soundAlerts ? <Volume2 className="w-4 h-4 text-cyan-400" /> : <VolumeX className="w-4 h-4 text-slate-500" />}
              </button>

              {/* Trader's Scratchpad Toggle */}
              <button
                onClick={() => setScratchpadOpen(prev => !prev)}
                className={`px-3 py-1.5 rounded-xl border text-xs font-semibold transition flex items-center gap-1.5 ${
                  scratchpadOpen
                    ? 'bg-amber-500/20 text-amber-300 border-amber-500/40 shadow-sm'
                    : 'bg-[#070a10] text-slate-400 border-white/[0.08] hover:text-slate-200'
                }`}
                title="Toggle Trader's Scratchpad Journal (J)"
              >
                <Edit3 className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Journal</span>
              </button>

              {/* Keyboard Shortcuts */}
              <button
                onClick={() => setShowHotkeysModal(true)}
                className="p-2 rounded-xl bg-[#070a10] text-slate-400 border border-white/[0.08] hover:text-cyan-400 transition"
                title="Keyboard Shortcuts (?)"
              >
                <Keyboard className="w-4 h-4" />
              </button>

              {/* Export CSV */}
              <button
                onClick={handleExportIntradayCSV}
                className="p-2 rounded-xl bg-[#070a10] text-slate-400 border border-white/[0.08] hover:text-cyan-400 transition"
                title="Export Intraday Candlestick Data to CSV"
              >
                <Download className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* ── PINNED DESK WATCHLIST STRIP ── */}
          <div className="flex items-center gap-2 overflow-x-auto pb-1 scrollbar-none text-xs font-mono">
            <span className="text-[11px] font-sans font-bold text-slate-500 uppercase tracking-wider shrink-0 flex items-center gap-1">
              <Star className="w-3.5 h-3.5 text-amber-400 fill-amber-400" />
              Desk Watchlist:
            </span>
            {pinnedTickers.map((sym) => (
              <button
                key={sym}
                onClick={() => changeTicker(sym)}
                className={`px-2.5 py-1 rounded-xl border font-bold transition shrink-0 flex items-center gap-1.5 ${
                  ticker === sym
                    ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50 shadow-sm'
                    : 'bg-[#070a10] text-slate-400 border-white/[0.06] hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                <span>{sym.split('.')[0]}</span>
                {ticker === sym && <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse" />}
              </button>
            ))}
            <div className="h-4 w-px bg-white/[0.08] mx-1 shrink-0" />
            {QUICK_TICKERS.filter(q => q.market === scannerMarket && !pinnedTickers.includes(q.symbol)).slice(0, 6).map((q) => (
              <button
                key={q.symbol}
                onClick={() => changeTicker(q.symbol)}
                className="px-2.5 py-1 rounded-xl bg-[#070a10]/60 text-slate-500 hover:text-slate-300 border border-white/[0.04] hover:border-white/[0.1] font-medium transition shrink-0"
              >
                {q.name}
              </button>
            ))}
          </div>

          {/* ── INSTITUTIONAL TRAP ALERT BANNER ── */}
          {((data?.trap_detection && data.trap_detection.status !== 'NONE') || (data?.trap_alert && data.trap_alert.status !== 'NONE')) && (() => {
            const trap = data.trap_detection || data.trap_alert;
            return (
              <div className={`rounded-2xl p-3.5 border flex items-start gap-3 shadow-lg backdrop-blur-md animate-pulse ${
                trap.status === 'BULL_TRAP'
                  ? 'bg-rose-950/40 border-rose-500/40 text-rose-200 shadow-rose-950/30'
                  : 'bg-emerald-950/40 border-emerald-500/40 text-emerald-200 shadow-emerald-950/30'
              }`}>
                <AlertTriangle className={`w-5 h-5 shrink-0 ${trap.status === 'BULL_TRAP' ? 'text-rose-400' : 'text-emerald-400'}`} />
                <div className="flex-1">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-xs uppercase tracking-wide">{trap.title}</span>
                    <InfoBadge infoKey="institutional_trap_detector" />
                  </div>
                  <p className="text-xs text-slate-300 mt-0.5">{trap.desc}</p>
                </div>
              </div>
            );
          })()}

          {/* ── ACTIVE TICKER HEADLINE TELEMETRY (6 Responsive Cards) ── */}
          {data && (
            <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2.5 sm:gap-3">
              {/* Card 1: LTP & Session Range */}
              <div className={`bg-[#0b0f17]/90 rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between transition-all duration-300 shadow-md ${
                priceFlash === 'up'
                  ? 'border border-emerald-400/60 shadow-emerald-500/20'
                  : priceFlash === 'down'
                  ? 'border border-rose-400/60 shadow-rose-500/20'
                  : 'border border-white/[0.08] shadow-black/30'
              }`}>
                <div>
                  <div className="flex items-center justify-between gap-1">
                    <div className="flex items-center gap-1.5 truncate max-w-[130px]">
                      <button
                        onClick={() => togglePinTicker(ticker)}
                        className={`p-0.5 rounded transition ${
                          Boolean(pinnedTickers?.includes(ticker))
                            ? 'text-amber-400 hover:text-amber-300'
                            : 'text-slate-600 hover:text-slate-400'
                        }`}
                        title={Boolean(pinnedTickers?.includes(ticker)) ? 'Unpin from desk' : 'Pin to my desk'}
                      >
                        <Star className={`w-3.5 h-3.5 ${Boolean(pinnedTickers?.includes(ticker)) ? 'fill-amber-400 text-amber-400' : ''}`} />
                      </button>
                      <span className="text-xs font-semibold text-slate-300 truncate" title={data.company_name}>{data.company_name}</span>
                    </div>
                    <InfoBadge infoKey="live_prices" />
                  </div>
                  <div className="mt-1">
                    <h2 className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums transition-colors duration-300 ${
                      priceFlash === 'up' ? 'text-emerald-300' : priceFlash === 'down' ? 'text-rose-300' : 'text-white'
                    }`}>
                      {currSym}{data.current_price !== undefined ? Number(data.current_price).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : '—'}
                    </h2>
                    <div className="flex items-center justify-between gap-1 mt-0.5">
                      <span className={`text-xs font-bold font-mono tabular-nums flex items-center ${data.change >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {data.change >= 0 ? <ArrowUpRight className="w-3.5 h-3.5 mr-0.5 shrink-0" /> : <ArrowDownRight className="w-3.5 h-3.5 mr-0.5 shrink-0" />}
                        {data.change >= 0 ? '+' : ''}{Number(data.change || 0).toFixed(2)} ({data.change >= 0 ? '+' : ''}{Number(data.change_pct || 0).toFixed(2)}%)
                      </span>
                    </div>
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                    <span>O: <strong className="text-slate-200">{currSym}{Number(data.open || 0).toFixed(2)}</strong></span>
                    <span>H: <strong className="text-emerald-400">{currSym}{Number(data.high || 0).toFixed(2)}</strong></span>
                    <span>L: <strong className="text-rose-400">{currSym}{Number(data.low || 0).toFixed(2)}</strong></span>
                  </div>
                  {data.high > data.low && data.current_price ? (
                    <div className="mt-1.5 space-y-0.5">
                      <div className="w-full bg-slate-800/80 h-1 rounded-full overflow-hidden relative">
                        <div className="h-full bg-gradient-to-r from-rose-500 via-amber-400 to-emerald-500 w-full" />
                        <div
                          className="absolute top-0 bottom-0 w-1.5 bg-white rounded-full shadow-sm ring-1 ring-white/60"
                          style={{
                            left: `${Math.max(0, Math.min(100, ((data.current_price - data.low) / (data.high - data.low)) * 100))}%`
                          }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-[8px] text-slate-500 font-mono">
                        <span>Day Low</span>
                        <span>Day High</span>
                      </div>
                    </div>
                  ) : null}
                </div>
              </div>

              {/* Card 2: Intraday VWAP & Bands */}
              {(() => {
                const vwapDist = data.signals?.vwap_distance_pct ?? (
                  data.vwap ? Math.round(((data.current_price - data.vwap) / data.vwap) * 10000) / 100 : 0
                );
                const lastCandle = candles[candles.length - 1];
                const upper2 = data.upper_band_2 || lastCandle?.upper_band_2;
                const lower2 = data.lower_band_2 || lastCandle?.lower_band_2;
                const isAboveVwap = data.current_price >= data.vwap;
                return (
                  <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between shadow-md shadow-black/30">
                    <div>
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-300 flex items-center gap-1">
                          Session VWAP
                          <InfoBadge infoKey="vwap_bands" />
                        </span>
                        <span className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border uppercase tabular-nums ${
                          isAboveVwap ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                        }`}>
                          {isAboveVwap ? 'BULL' : 'BEAR'} ({vwapDist >= 0 ? '+' : ''}{vwapDist}%)
                        </span>
                      </div>
                      <div className="mt-1">
                        <p className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums ${isAboveVwap ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {currSym}{Number(data.vwap || 0).toFixed(2)}
                        </p>
                        <p className="text-xs text-slate-400 mt-0.5 truncate font-mono">
                          Dist: <span className="font-semibold text-slate-200">{currSym}{Math.abs(data.current_price - data.vwap).toFixed(2)}</span>
                        </p>
                      </div>
                    </div>

                    <div>
                      <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                        <span>+2σ: <strong className="text-slate-300">{upper2 ? `${currSym}${Number(upper2).toFixed(1)}` : '—'}</strong></span>
                        <span>-2σ: <strong className="text-slate-300">{lower2 ? `${currSym}${Number(lower2).toFixed(1)}` : '—'}</strong></span>
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[8px] text-slate-500 font-mono">
                        <span>-2σ Oversold</span>
                        <span className="text-cyan-400">{isAboveVwap ? 'Buyer Control' : 'Seller Control'}</span>
                        <span>+2σ Stretch</span>
                      </div>
                    </div>
                  </div>
                );
              })()}

              {/* Card 3: Relative Performance vs Benchmark */}
              <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between shadow-md shadow-black/30">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-300 flex items-center gap-1">
                      Relative Strength
                      <InfoBadge infoKey="benchmark_relative_strength" />
                    </span>
                    <span className="text-[10px] font-mono text-slate-400 font-bold px-1.5 py-0.5 bg-[#070a10] border border-white/[0.06] rounded">
                      vs {data.relative_strength?.benchmark_name?.replace('NIFTY ', '') || 'Index'}
                    </span>
                  </div>
                  <div className="mt-1">
                    <p className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums ${(data.relative_strength?.relative_perf_pct ?? data.relative_strength?.alpha_pct ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {(data.relative_strength?.relative_perf_pct ?? data.relative_strength?.alpha_pct ?? 0) >= 0 ? '+' : ''}{Number(data.relative_strength?.relative_perf_pct ?? data.relative_strength?.alpha_pct ?? 0).toFixed(2)}%
                    </p>
                    <p className="text-xs text-slate-400 mt-0.5 truncate font-mono">
                      Spread: <span className="font-semibold text-slate-200">{data.relative_strength?.status || 'Neutral'}</span>
                    </p>
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                    <span>Idx: <strong className={data.relative_strength?.benchmark_change_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>{data.relative_strength?.benchmark_change_pct >= 0 ? '+' : ''}{Number(data.relative_strength?.benchmark_change_pct || 0).toFixed(2)}%</strong></span>
                    <span className="text-slate-300 truncate max-w-[130px]">{data.relative_strength?.status || 'Tracking'}</span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[8px] text-slate-500 font-mono">
                    <span>Lagging</span>
                    <span className={(data.relative_strength?.relative_perf_pct ?? data.relative_strength?.alpha_pct ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                      {(data.relative_strength?.relative_perf_pct ?? data.relative_strength?.alpha_pct ?? 0) >= 0 ? 'Outperforming' : 'Underperforming'}
                    </span>
                    <span>Leading</span>
                  </div>
                </div>
              </div>

              {/* Card 4: Pre-Market Gap Intelligence */}
              <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between shadow-md shadow-black/30">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-300 flex items-center gap-1">
                      Pre-Market Gap
                      <InfoBadge infoKey="pre_market_gap" />
                    </span>
                    <span className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border uppercase tabular-nums ${
                      (data.gap_analysis?.gap_pct || 0) >= 0 ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                    }`}>
                      {data.gap_analysis?.gap_type?.replace(/_/g, ' ') || 'FLAT'}
                    </span>
                  </div>
                  <div className="mt-1">
                    <p className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums ${(data.gap_analysis?.gap_pct || 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {(data.gap_analysis?.gap_pct || 0) >= 0 ? '+' : ''}{Number(data.gap_analysis?.gap_pct || 0).toFixed(2)}%
                    </p>
                    <p className="text-xs text-slate-400 mt-0.5 font-mono">
                      Points: <span className="font-semibold text-slate-200">{currSym}{Number(data.gap_analysis?.gap_pts || 0).toFixed(2)}</span>
                    </p>
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                    <span>PDC: <strong className="text-slate-200">{currSym}{Number(data.gap_analysis?.prev_close || data.prev_close || 0).toFixed(2)}</strong></span>
                    <span>Fill: <strong className={data.gap_analysis?.gap_filled ? 'text-emerald-400' : 'text-amber-400'}>
                      {data.gap_analysis?.gap_filled ? 'FILLED' : `OPEN (${currSym}${Number(data.gap_analysis?.gap_fill_dist || 0).toFixed(1)})`}
                    </strong></span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[8px] text-slate-500 font-mono">
                    <span>Gap Open</span>
                    <span className="text-amber-400 truncate max-w-[130px]">{data.gap_analysis?.directive?.split('—')[0] || 'Gap Setup'}</span>
                    <span>Fill Level</span>
                  </div>
                </div>
              </div>

              {/* Card 5: Composite Quant Bias Score */}
              {(() => {
                const quantScore = data.signals?.quant_score || 0;
                const checklist = data.signals?.checklist || [];
                const bullCount = data.signals?.bullish_count ?? checklist.filter(c => c.status === 'BULLISH').length;
                const bearCount = data.signals?.bearish_count ?? checklist.filter(c => c.status === 'BEARISH').length;
                const totalTested = Math.max(1, bullCount + bearCount);
                const confPct = data.signals?.confidence_pct ?? Math.round((bullCount / totalTested) * 100);

                return (
                  <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between shadow-md shadow-black/30">
                    <div>
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-300 flex items-center gap-1">
                          Quant Bias
                          <InfoBadge infoKey="intraday_quant_score" />
                        </span>
                        <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded border uppercase ${
                          String(data.signals?.overall_bias || '').toUpperCase().includes('BUY')
                            ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                            : String(data.signals?.overall_bias || '').toUpperCase().includes('SELL')
                            ? 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                            : 'bg-amber-500/15 text-amber-400 border-amber-500/30'
                        }`}>
                          {data.signals?.overall_bias || 'NEUTRAL'}
                        </span>
                      </div>
                      <div className="mt-1">
                        <div className="flex items-baseline gap-1">
                          <span className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums ${quantScore >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                            {quantScore >= 0 ? '+' : ''}{quantScore}
                          </span>
                          <span className="text-[11px] text-slate-500 font-mono">/ 100</span>
                        </div>
                        <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mt-1.5">
                          <div
                            className={`h-full transition-all duration-500 ${quantScore >= 0 ? 'bg-emerald-400' : 'bg-rose-400'}`}
                            style={{ width: `${Math.min(100, Math.abs(quantScore))}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    <div>
                      <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                        <span>Bull: <strong className="text-emerald-400">{bullCount}</strong></span>
                        <span>Bear: <strong className="text-rose-400">{bearCount}</strong></span>
                        <span>Conf: <strong className="text-cyan-300">{confPct}%</strong></span>
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[8px] text-slate-500 font-mono">
                        <span>Bearish</span>
                        <span className="text-slate-400">{data.signals?.risk_regime?.split('(')[0] || 'Multi-Model'}</span>
                        <span>Bullish</span>
                      </div>
                    </div>
                  </div>
                );
              })()}

              {/* Card 6: Supertrend & Momentum Signal */}
              <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-3.5 flex flex-col justify-between shadow-md shadow-black/30">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-300 flex items-center gap-1">
                      Supertrend
                      <InfoBadge infoKey="supertrend" />
                    </span>
                    <span className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border ${
                      data.supertrend_dir === 1 ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                    }`}>
                      {data.supertrend_dir === 1 ? '▲ BULL' : '▼ BEAR'}
                    </span>
                  </div>
                  <div className="mt-1">
                    <p className={`text-xl sm:text-2xl font-black font-mono tracking-tight tabular-nums ${data.supertrend_dir === 1 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {currSym}{Number(data.supertrend || 0).toFixed(2)}
                    </p>
                    <p className="text-xs text-slate-400 mt-0.5 font-mono tabular-nums">
                      RSI:{' '}
                      <span className={`font-bold ${data.rsi >= 70 ? 'text-rose-400' : data.rsi <= 30 ? 'text-emerald-400' : 'text-slate-200'}`}>
                        {Number(data.rsi || 50).toFixed(1)}
                      </span>
                      {data.rsi >= 70 && <span className="text-rose-400 ml-1 text-[9px] font-bold">OB</span>}
                      {data.rsi <= 30 && <span className="text-emerald-400 ml-1 text-[9px] font-bold">OS</span>}
                    </p>
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[10px] text-slate-400 mt-2 pt-2 border-t border-white/[0.06] font-mono tabular-nums">
                    <span>ATR: <strong className="text-amber-400">{currSym}{data.atr ? Number(data.atr).toFixed(1) : '—'}</strong></span>
                    <span>EMA: <strong className={data.ema9 > data.ema21 ? 'text-emerald-400' : 'text-rose-400'}>{data.ema9 > data.ema21 ? '9>21 Bull' : '9<21 Bear'}</strong></span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[8px] text-slate-500 font-mono">
                    <span>Stop Level</span>
                    <span className="text-slate-400">Trailing Anchor</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ── CIRCUIT LIMIT CORRIDOR & AUCTION FREEZE MONITOR ── */}
          {data?.circuit_bands && (
            <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-4 backdrop-blur-md shadow-lg shadow-black/30 space-y-2.5">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className={`p-1.5 rounded-lg border ${
                    data.circuit_bands.circuit_status === 'APPROACHING_UPPER_CIRCUIT'
                      ? 'bg-amber-500/15 border-amber-500/30 text-amber-400'
                      : data.circuit_bands.circuit_status === 'APPROACHING_LOWER_CIRCUIT'
                      ? 'bg-rose-500/15 border-rose-500/30 text-rose-400'
                      : 'bg-emerald-500/10 border-emerald-500/20 text-emerald-400'
                  }`}>
                    {data.circuit_bands.circuit_status !== 'NORMAL' ? (
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                    ) : (
                      <ShieldCheck className="w-4 h-4 shrink-0" />
                    )}
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-xs font-bold text-white tracking-wide uppercase font-mono">
                        Circuit Limits &amp; Volatility Corridor
                      </h3>
                      <InfoBadge infoKey="circuit_limits" />
                    </div>
                    <p className="text-[11px] text-slate-400 font-mono">
                      Band: <strong className="text-slate-200">±{data.circuit_bands.band_pct}%</strong> from Prev Close ({currSym}{Number(data.prev_close || data.open || 0).toFixed(2)})
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 self-start sm:self-auto">
                  {data.circuit_bands.circuit_status === 'APPROACHING_UPPER_CIRCUIT' ? (
                    <span className="px-2.5 py-1 rounded-full text-xs font-bold font-mono bg-amber-500/20 text-amber-300 border border-amber-500/40 animate-pulse flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5" /> ⚠️ UPPER CIRCUIT IMMINENT (&lt;1% away)
                    </span>
                  ) : data.circuit_bands.circuit_status === 'APPROACHING_LOWER_CIRCUIT' ? (
                    <span className="px-2.5 py-1 rounded-full text-xs font-bold font-mono bg-rose-500/20 text-rose-300 border border-rose-500/40 animate-pulse flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5" /> ⚠️ LOWER CIRCUIT IMMINENT (&lt;1% away)
                    </span>
                  ) : (
                    <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center gap-1.5">
                      <ShieldCheck className="w-3.5 h-3.5" /> Normal Trading Band (±{data.circuit_bands.band_pct}%)
                    </span>
                  )}
                </div>
              </div>

              {/* Visual Corridor Bar */}
              {(() => {
                const cb = data.circuit_bands;
                const lower = cb.lower_band || (data.current_price * 0.9);
                const upper = cb.upper_band || (data.current_price * 1.1);
                const bandRange = Math.max(0.01, upper - lower);
                const currPos = Math.max(0, Math.min(100, ((data.current_price - lower) / bandRange) * 100));
                const prevClosePos = data.prev_close ? Math.max(0, Math.min(100, ((data.prev_close - lower) / bandRange) * 100)) : 50;
                const lowPos = data.low ? Math.max(0, Math.min(100, ((data.low - lower) / bandRange) * 100)) : currPos;
                const highPos = data.high ? Math.max(0, Math.min(100, ((data.high - lower) / bandRange) * 100)) : currPos;
                const sessionRangeWidth = Math.max(1.5, highPos - lowPos);

                return (
                  <div className="space-y-1.5 pt-1">
                    <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
                      {/* Left: LC */}
                      <div className="md:col-span-3 p-2.5 rounded-xl bg-[#070a10] border border-rose-500/20 flex items-center justify-between">
                        <div>
                          <span className="text-[10px] text-slate-400 uppercase font-mono font-bold block">
                            Lower Circuit (LC)
                          </span>
                          <span className="text-base font-black font-mono text-rose-400 tabular-nums">
                            {currSym}{Number(lower).toFixed(2)}
                          </span>
                        </div>
                        <div className="text-right">
                          <span className="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30">
                            -{Number(cb.dist_to_lower_pct || 0).toFixed(1)}% cushion
                          </span>
                          <span className="text-[9px] text-slate-500 block font-mono mt-0.5">Floor Freeze</span>
                        </div>
                      </div>

                      {/* Center Track */}
                      <div className="md:col-span-6 px-1 space-y-1">
                        <div className="relative w-full h-4 bg-slate-950 rounded-full border border-slate-800 overflow-visible">
                          <div
                            className="absolute top-0 bottom-0 bg-gradient-to-r from-rose-500/25 via-cyan-500/25 to-emerald-500/25 rounded-full border-t border-b border-cyan-400/30"
                            style={{
                              left: `${lowPos}%`,
                              width: `${sessionRangeWidth}%`,
                            }}
                            title={`Session Range: ${currSym}${Number(data.low || 0).toFixed(2)} - ${currSym}${Number(data.high || 0).toFixed(2)}`}
                          />
                          <div
                            className="absolute top-[-2px] bottom-[-2px] w-0.5 bg-slate-400 z-10"
                            style={{ left: `${prevClosePos}%` }}
                            title={`Previous Close: ${currSym}${Number(data.prev_close || 0).toFixed(2)}`}
                          >
                            <span className="absolute -top-3.5 -translate-x-1/2 text-[8px] font-mono text-slate-400 font-bold whitespace-nowrap">
                              PC
                            </span>
                          </div>
                          <div
                            className="absolute top-[-4px] bottom-[-4px] w-2 -ml-1 rounded-full bg-cyan-400 shadow-[0_0_8px_#22d3ee] z-20 transition-all duration-300"
                            style={{ left: `${currPos}%` }}
                            title={`Current Price: ${currSym}${Number(data.current_price || 0).toFixed(2)}`}
                          />
                        </div>

                        <div className="flex items-center justify-between text-[9px] text-slate-500 font-mono pt-1">
                          <span>LC ({currSym}{Number(lower).toFixed(1)})</span>
                          <span className="text-slate-400">
                            LTP: <strong className="text-cyan-300">{currSym}{Number(data.current_price || 0).toFixed(2)}</strong> ({currPos.toFixed(0)}% of band)
                          </span>
                          <span>UC ({currSym}{Number(upper).toFixed(1)})</span>
                        </div>
                      </div>

                      {/* Right: UC */}
                      <div className="md:col-span-3 p-2.5 rounded-xl bg-[#070a10] border border-emerald-500/20 flex items-center justify-between">
                        <div>
                          <span className="text-[10px] text-slate-400 uppercase font-mono font-bold block">
                            Upper Circuit (UC)
                          </span>
                          <span className="text-base font-black font-mono text-emerald-400 tabular-nums">
                            {currSym}{Number(upper).toFixed(2)}
                          </span>
                        </div>
                        <div className="text-right">
                          <span className="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                            +{Number(cb.dist_to_upper_pct || 0).toFixed(1)}% cushion
                          </span>
                          <span className="text-[9px] text-slate-500 block font-mono mt-0.5">Ceiling Freeze</span>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>
          )}

          {/* ── MAIN WORKSTATION GRID (Chart & Plan Left, Microstructure Sidebar Right) ── */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">

            {/* ── LEFT DESK: CHART + BATTLE PLAN + JOURNAL (8 Spans) ── */}
            <div className="xl:col-span-8 space-y-4">

              {/* Candlestick & Technical Canvas Card */}
              <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-4 backdrop-blur-md shadow-xl space-y-3">

                {/* Tool Ribbon */}
                <div className="flex flex-wrap items-center justify-between gap-2.5 pb-2 border-b border-white/[0.06]">
                  {/* Left: Timeframe pills & View Presets */}
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {/* Timeframe Selector */}
                    <div className="flex items-center bg-[#070a10] p-0.5 rounded-xl border border-white/[0.08]">
                      {TIMEFRAMES.map((tf) => (
                        <button
                          key={tf.interval}
                          onClick={() => {
                            setCandleInterval(tf.interval);
                            setPeriod(tf.period);
                          }}
                          className={`px-2.5 py-1 rounded-lg text-xs font-mono font-bold transition ${
                            candleInterval === tf.interval
                              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {tf.label}
                        </button>
                      ))}
                    </div>

                    {/* View Presets */}
                    <div className="hidden sm:flex items-center bg-[#070a10] p-0.5 rounded-xl border border-white/[0.08]">
                      {VIEW_PRESETS.map((p) => (
                        <button
                          key={p.id}
                          onClick={() => applyViewPreset(p.id)}
                          className={`px-2 py-1 rounded-lg text-[11px] font-semibold transition ${
                            activePreset === p.id
                              ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>

                    {/* Candle Mode */}
                    <div className="flex items-center bg-[#070a10] p-0.5 rounded-xl border border-white/[0.08]">
                      <button
                        onClick={() => setCandleMode('regular')}
                        className={`px-2 py-1 rounded-lg text-xs font-semibold transition ${
                          candleMode === 'regular'
                            ? 'bg-slate-800 text-white font-bold'
                            : 'text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        Candles
                      </button>
                      <button
                        onClick={() => setCandleMode('heikin_ashi')}
                        className={`px-2 py-1 rounded-lg text-xs font-semibold transition ${
                          candleMode === 'heikin_ashi'
                            ? 'bg-slate-800 text-white font-bold'
                            : 'text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        Heikin Ashi
                      </button>
                    </div>
                  </div>

                  {/* Right: Overlays Dropdown, Price Alert, Fullscreen */}
                  <div className="flex items-center gap-2">
                    {/* Overlays Popover Toggle */}
                    <div className="relative">
                      <button
                        onClick={() => setShowOverlaysMenu(!showOverlaysMenu)}
                        className={`px-2.5 py-1 rounded-xl border text-xs font-semibold flex items-center gap-1.5 transition ${
                          showOverlaysMenu
                            ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                            : 'bg-[#070a10] text-slate-400 border-white/[0.08] hover:text-slate-200'
                        }`}
                      >
                        <Layers className="w-3.5 h-3.5" />
                        <span>Overlays</span>
                        <ChevronDown className="w-3 h-3" />
                      </button>

                      {/* Dropdown Menu */}
                      {showOverlaysMenu && (
                        <div className="absolute right-0 top-full mt-1.5 w-60 bg-[#0b0f17] border border-slate-700/80 rounded-2xl p-2.5 shadow-2xl z-50 space-y-1.5 text-xs">
                          <span className="text-[10px] font-mono text-slate-500 uppercase px-2 font-bold block pb-1 border-b border-white/[0.06]">
                            Chart Overlays &amp; Indicators
                          </span>
                          {[
                            { label: 'Session VWAP Line', checked: showVWAP, toggle: () => setShowVWAP(!showVWAP) },
                            { label: 'VWAP ±1σ, ±2σ Bands', checked: showVWAPBands, toggle: () => setShowVWAPBands(!showVWAPBands) },
                            { label: 'Supertrend (10, 3)', checked: showSupertrend, toggle: () => setShowSupertrend(!showSupertrend) },
                            { label: 'EMA 9 & EMA 21 Ribbon', checked: showEMA, toggle: () => setShowEMA(!showEMA) },
                            { label: '200 EMA Anchor', checked: showEMA200, toggle: () => setShowEMA200(!showEMA200) },
                            { label: 'Bollinger Bands (20, 2σ)', checked: showBollinger, toggle: () => setShowBollinger(!showBollinger) },
                            { label: 'CPR Cloud (Pivot, TC, BC)', checked: showCPR, toggle: () => setShowCPR(!showCPR) },
                            { label: 'Camarilla Levels (H3/H4, L3/L4)', checked: showCamarilla, toggle: () => setShowCamarilla(!showCamarilla) },
                            { label: 'ORB 15m Range Corridor', checked: showORB, toggle: () => setShowORB(!showORB) },
                            { label: 'Previous Day High / Low', checked: showPDH, toggle: () => setShowPDH(!showPDH) },
                            { label: 'Execution Bracket (Entry/Stop/Targets)', checked: showBracket, toggle: () => setShowBracket(!showBracket) },
                          ].map((item, idx) => (
                            <label key={idx} className="flex items-center justify-between px-2 py-1 hover:bg-slate-900 rounded-lg cursor-pointer">
                              <span className="text-slate-300 font-medium">{item.label}</span>
                              <input
                                type="checkbox"
                                checked={item.checked}
                                onChange={item.toggle}
                                className="rounded bg-slate-950 border-slate-700 text-cyan-500 focus:ring-0"
                              />
                            </label>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Price Alert Mini */}
                    <div className="flex items-center bg-[#070a10] border border-white/[0.08] rounded-xl px-2 py-1 gap-1.5 text-xs font-mono">
                      <Bell className={`w-3.5 h-3.5 ${alertPrice ? 'text-amber-400' : 'text-slate-500'}`} />
                      <input
                        type="number"
                        step="any"
                        value={alertPrice}
                        onChange={(e) => {
                          setAlertPrice(e.target.value);
                          setAlertTriggered(false);
                          if (data?.current_price && parseFloat(e.target.value) > data.current_price) {
                            setAlertAbove(true);
                          } else {
                            setAlertAbove(false);
                          }
                        }}
                        placeholder="Alert Price"
                        className="w-16 bg-transparent text-white focus:outline-none placeholder-slate-600 text-xs tabular-nums"
                      />
                      {alertPrice && (
                        <button
                          onClick={() => {
                            setAlertPrice('');
                            setAlertTriggered(false);
                          }}
                          className="text-slate-500 hover:text-white"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      )}
                    </div>

                    {/* Fullscreen Button */}
                    <button
                      onClick={() => setFullscreenChart(!fullscreenChart)}
                      className="p-1.5 rounded-xl bg-[#070a10] text-slate-400 border border-white/[0.08] hover:text-slate-200 transition"
                      title={fullscreenChart ? 'Exit Fullscreen' : 'Fullscreen Chart'}
                    >
                      {fullscreenChart ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
                    </button>
                  </div>
                </div>

                {/* Live / Crosshair Inspection HUD Strip */}
                <div className="min-h-[22px] px-1 flex items-center justify-between text-xs font-mono tabular-nums overflow-x-auto scrollbar-none">
                  {candles.length > 0 ? (() => {
                    const lastCandle = candles[candles.length - 1];
                    const active = hoveredCandle || lastCandle;
                    const isLive = !hoveredCandle;
                    return (
                      <div className="flex items-center gap-3 text-[11px] text-slate-400 flex-wrap">
                        <span className="text-slate-500">
                          {isLive ? 'LIVE' : 'INSPECT'}: <strong className="text-white">{active.time}</strong>
                        </span>
                        <span>O: <strong className="text-slate-200">{Number(active.open).toFixed(2)}</strong></span>
                        <span>H: <strong className="text-emerald-400">{Number(active.high).toFixed(2)}</strong></span>
                        <span>L: <strong className="text-rose-400">{Number(active.low).toFixed(2)}</strong></span>
                        <span>C: <strong className={active.close >= active.open ? 'text-emerald-400' : 'text-rose-400'}>{Number(active.close).toFixed(2)}</strong></span>
                        <span>Vol: <strong className="text-slate-300">{Number(active.volume || 0).toLocaleString()}</strong></span>
                        {showVWAP && active.vwap && <span>VWAP: <strong className="text-cyan-300">{Number(active.vwap).toFixed(2)}</strong></span>}
                        {showSupertrend && active.supertrend && (
                          <span>ST: <strong className={active.supertrend_dir === 1 ? 'text-emerald-400' : 'text-rose-400'}>{Number(active.supertrend).toFixed(2)}</strong></span>
                        )}
                        {active.rsi && <span>RSI: <strong className={active.rsi >= 70 ? 'text-rose-400' : active.rsi <= 30 ? 'text-emerald-400' : 'text-slate-300'}>{Number(active.rsi).toFixed(1)}</strong></span>}
                        {active.rvol && active.rvol >= 1.5 && (
                          <span className="text-amber-400 font-bold bg-amber-500/15 px-1 rounded">RVOL {active.rvol}×</span>
                        )}
                      </div>
                    );
                  })() : (
                    <span className="text-slate-500 italic text-[10px]">Awaiting high-frequency market stream...</span>
                  )}
                </div>

                {/* High-Resolution Candlestick SVG Canvas */}
                <div className={`relative w-full overflow-hidden bg-[#070a10] rounded-2xl border border-white/[0.06] ${fullscreenChart ? 'fixed inset-4 z-50 p-4 bg-[#070a10]/98 shadow-2xl flex flex-col justify-center' : ''}`}>
                  {loading && (
                    <div className="absolute inset-0 bg-[#070a10]/80 backdrop-blur-sm flex items-center justify-center z-20">
                      <div className="flex items-center gap-2 text-cyan-400 text-sm font-semibold">
                        <RefreshCw className="w-5 h-5 animate-spin" />
                        Loading High-Frequency Feed...
                      </div>
                    </div>
                  )}

                  {error && (
                    <div className="h-72 flex flex-col items-center justify-center p-6 text-center space-y-3">
                      <div className="flex items-center gap-2 text-rose-400 text-sm font-semibold">
                        <AlertCircle className="w-5 h-5 shrink-0" />
                        <span>{error}</span>
                      </div>
                      <p className="text-xs text-slate-400 max-w-md">
                        Intraday chart data may be temporarily unavailable for {ticker}. Select an active stock to continue:
                      </p>
                      <div className="flex flex-wrap items-center justify-center gap-2 pt-2">
                        {['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'SILVERBEES.NS', 'NVDA', 'AAPL'].map(sym => (
                          <button
                            key={sym}
                            onClick={() => changeTicker(sym)}
                            className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 hover:border-cyan-500/50 text-xs font-mono font-bold text-slate-200 hover:text-cyan-400 transition"
                          >
                            {sym}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {!loading && !error && candles.length > 0 && (
                    <svg
                      viewBox={`0 0 ${chartWidth} ${chartHeight}`}
                      className="w-full h-auto cursor-crosshair select-none touch-none"
                      onTouchStart={handleChartTouch}
                      onTouchMove={handleChartTouch}
                      onTouchEnd={handleChartTouchEnd}
                      onTouchCancel={handleChartTouchEnd}
                      style={{ touchAction: "none" }}
                      onMouseLeave={() => { setHoveredCandle(null); setHoveredX(null); setHoveredY(null); }}
                      onMouseMove={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const currentX = ((e.clientX - rect.left) / rect.width) * chartWidth;
                        const currentY = ((e.clientY - rect.top) / rect.height) * chartHeight;
                        setHoveredX(currentX);
                        setHoveredY(currentY);

                        const innerW = chartWidth - padding.left - padding.right;
                        const relX = currentX - padding.left;
                        const candleIdx = Math.round((relX / Math.max(innerW, 1)) * (candles.length - 1));
                        if (candleIdx >= 0 && candleIdx < candles.length) {
                          setHoveredCandle(candles[candleIdx]);
                        }
                      }}
                    >
                      {/* Horizontal Price Grid Lines */}
                      {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
                        const p = priceMin + (priceMax - priceMin) * (1 - pct);
                        const y = yScale(p);
                        return (
                          <g key={i}>
                            <line
                              x1={padding.left}
                              y1={y}
                              x2={chartWidth - padding.right}
                              y2={y}
                              stroke="#ffffff"
                              strokeOpacity={0.06}
                              strokeDasharray="2 3"
                            />
                            <text
                              x={chartWidth - padding.right + 6}
                              y={y + 3}
                              fill="#64748b"
                              fontSize="8.5"
                              fontFamily="monospace"
                              textAnchor="start"
                            >
                              {p.toFixed(2)}
                            </text>
                          </g>
                        );
                      })}

                      {/* Previous Day High / Low Lines */}
                      {showPDH && data?.pivots?.daily_levels && (() => {
                        const { pdh, pdl } = data.pivots.daily_levels;
                        const yPdh = yScale(pdh);
                        const yPdl = yScale(pdl);
                        return (
                          <g>
                            <line x1={padding.left} y1={yPdh} x2={chartWidth - padding.right} y2={yPdh} stroke="#3b82f6" strokeWidth="1" strokeDasharray="4 3" strokeOpacity={0.7} />
                            <text x={padding.left + 6} y={yPdh - 3} fill="#60a5fa" fontSize="8" fontFamily="monospace">PDH ({Number(pdh).toFixed(2)})</text>

                            <line x1={padding.left} y1={yPdl} x2={chartWidth - padding.right} y2={yPdl} stroke="#3b82f6" strokeWidth="1" strokeDasharray="4 3" strokeOpacity={0.7} />
                            <text x={padding.left + 6} y={yPdl + 9} fill="#60a5fa" fontSize="8" fontFamily="monospace">PDL ({Number(pdl).toFixed(2)})</text>
                          </g>
                        );
                      })()}

                      {/* Opening Range Breakout (ORB 15m) Box */}
                      {showORB && data?.orb?.high_15m && (() => {
                        const { high_15m, low_15m } = data.orb;
                        const yH = yScale(high_15m);
                        const yL = yScale(low_15m);
                        const rectW = chartWidth - padding.left - padding.right;
                        return (
                          <g>
                            <rect x={padding.left} y={Math.min(yH, yL)} width={rectW} height={Math.max(Math.abs(yL - yH), 2)} fill="#f59e0b" fillOpacity={0.04} stroke="#f59e0b" strokeWidth="0.8" strokeDasharray="3 3" />
                            <text x={padding.left + 6} y={yH - 4} fill="#f59e0b" fontSize="8" fontFamily="monospace" fontWeight="bold">ORB 15m High ({Number(high_15m).toFixed(2)})</text>
                            <text x={padding.left + 6} y={yL + 10} fill="#f59e0b" fontSize="8" fontFamily="monospace" fontWeight="bold">ORB 15m Low ({Number(low_15m).toFixed(2)})</text>
                          </g>
                        );
                      })()}

                      {/* CPR Support/Resistance Cloud */}
                      {showCPR && data?.pivots?.cpr && (() => {
                        const { tc, bc, pivot } = data.pivots.cpr;
                        if (!tc || !bc) return null;
                        const yTc = yScale(tc);
                        const yBc = yScale(bc);
                        const yP = yScale(pivot);
                        return (
                          <g>
                            <rect x={padding.left} y={Math.min(yTc, yBc)} width={chartWidth - padding.left - padding.right} height={Math.max(Math.abs(yBc - yTc), 2)} fill="#6366f1" fillOpacity={0.07} />
                            <line x1={padding.left} y1={yP} x2={chartWidth - padding.right} y2={yP} stroke="#6366f1" strokeWidth="1" strokeDasharray="3 2" strokeOpacity={0.7} />
                            <text x={padding.left + 6} y={yP - 3} fill="#818cf8" fontSize="8" fontFamily="monospace">CPR Pivot ({Number(pivot).toFixed(2)})</text>
                          </g>
                        );
                      })()}

                      {/* Camarilla H3/H4 and L3/L4 Lines */}
                      {showCamarilla && data?.pivots?.camarilla && (() => {
                        const { h4, h3, l3, l4 } = data.pivots.camarilla;
                        return (
                          <g>
                            <line x1={padding.left} y1={yScale(h4)} x2={chartWidth - padding.right} y2={yScale(h4)} stroke="#ef4444" strokeWidth="1" strokeDasharray="2 2" strokeOpacity={0.8} />
                            <text x={chartWidth - padding.right - 6} y={yScale(h4) - 3} fill="#ef4444" fontSize="8" fontFamily="monospace" textAnchor="end">H4 Breakout ({Number(h4).toFixed(2)})</text>

                            <line x1={padding.left} y1={yScale(h3)} x2={chartWidth - padding.right} y2={yScale(h3)} stroke="#f97316" strokeWidth="1" strokeDasharray="3 2" strokeOpacity={0.8} />
                            <text x={chartWidth - padding.right - 6} y={yScale(h3) - 3} fill="#f97316" fontSize="8" fontFamily="monospace" textAnchor="end">H3 Short Reversal ({Number(h3).toFixed(2)})</text>

                            <line x1={padding.left} y1={yScale(l3)} x2={chartWidth - padding.right} y2={yScale(l3)} stroke="#10b981" strokeWidth="1" strokeDasharray="3 2" strokeOpacity={0.8} />
                            <text x={chartWidth - padding.right - 6} y={yScale(l3) + 9} fill="#10b981" fontSize="8" fontFamily="monospace" textAnchor="end">L3 Long Reversal ({Number(l3).toFixed(2)})</text>

                            <line x1={padding.left} y1={yScale(l4)} x2={chartWidth - padding.right} y2={yScale(l4)} stroke="#06b6d4" strokeWidth="1" strokeDasharray="2 2" strokeOpacity={0.8} />
                            <text x={chartWidth - padding.right - 6} y={yScale(l4) + 9} fill="#06b6d4" fontSize="8" fontFamily="monospace" textAnchor="end">L4 Breakdown ({Number(l4).toFixed(2)})</text>
                          </g>
                        );
                      })()}

                      {/* Bollinger Bands (20, 2σ) Area & Lines */}
                      {showBollinger && (() => {
                        const validWithIdx = candles.map((c, i) => ({ c, i })).filter(item => item.c.bb_upper > 0 && item.c.bb_lower > 0);
                        if (validWithIdx.length < 2) return null;
                        const topPoints = validWithIdx.map(item => `${xScale(item.i)},${yScale(item.c.bb_upper)}`);
                        const botPoints = validWithIdx.slice().reverse().map(item => `${xScale(item.i)},${yScale(item.c.bb_lower)}`);
                        const midPoints = validWithIdx.map(item => `${xScale(item.i)},${yScale(item.c.bb_middle || ((item.c.bb_upper + item.c.bb_lower) / 2))}`);
                        const polyPoints = [...topPoints, ...botPoints].join(' ');
                        return (
                          <g>
                            <polygon points={polyPoints} fill="#38bdf8" fillOpacity={0.04} />
                            <polyline points={topPoints.join(' ')} fill="none" stroke="#38bdf8" strokeWidth="0.8" strokeDasharray="2 2" strokeOpacity={0.5} />
                            <polyline points={midPoints.join(' ')} fill="none" stroke="#38bdf8" strokeWidth="0.8" strokeDasharray="1 2" strokeOpacity={0.4} />
                            <polyline points={botPoints.join(' ')} fill="none" stroke="#38bdf8" strokeWidth="0.8" strokeDasharray="2 2" strokeOpacity={0.5} />
                          </g>
                        );
                      })()}

                      {/* VWAP Volatility Bands Area */}
                      {showVWAPBands && (() => {
                        const validWithIdx = candles.map((c, i) => ({ c, i })).filter(item => item.c.upper_band_2 > 0 && item.c.lower_band_2 > 0);
                        if (validWithIdx.length < 2) return null;
                        const topPoints = validWithIdx.map(item => `${xScale(item.i)},${yScale(item.c.upper_band_2)}`);
                        const botPoints = validWithIdx.slice().reverse().map(item => `${xScale(item.i)},${yScale(item.c.lower_band_2)}`);
                        const polyPoints = [...topPoints, ...botPoints].join(' ');
                        return (
                          <polygon points={polyPoints} fill="#06b6d4" fillOpacity={0.05} />
                        );
                      })()}

                      {/* VWAP ±2σ Band Lines */}
                      {showVWAPBands && (
                        <>
                          <polyline
                            points={candles.map((c, i) => c.upper_band_2 > 0 ? `${xScale(i)},${yScale(c.upper_band_2)}` : null).filter(Boolean).join(' ')}
                            fill="none"
                            stroke="#06b6d4"
                            strokeWidth="1"
                            strokeDasharray="3 3"
                            strokeOpacity={0.5}
                          />
                          <polyline
                            points={candles.map((c, i) => c.lower_band_2 > 0 ? `${xScale(i)},${yScale(c.lower_band_2)}` : null).filter(Boolean).join(' ')}
                            fill="none"
                            stroke="#06b6d4"
                            strokeWidth="1"
                            strokeDasharray="3 3"
                            strokeOpacity={0.5}
                          />
                        </>
                      )}

                      {/* Session VWAP Line */}
                      {showVWAP && (
                        <polyline
                          points={candles.map((c, i) => c.vwap > 0 ? `${xScale(i)},${yScale(c.vwap)}` : null).filter(Boolean).join(' ')}
                          fill="none"
                          stroke="#22d3ee"
                          strokeWidth="1.8"
                        />
                      )}

                      {/* EMA 9 Line */}
                      {showEMA && (
                        <polyline
                          points={candles.map((c, i) => c.ema9 > 0 ? `${xScale(i)},${yScale(c.ema9)}` : null).filter(Boolean).join(' ')}
                          fill="none"
                          stroke="#38bdf8"
                          strokeWidth="1.2"
                          strokeOpacity={0.9}
                        />
                      )}

                      {/* EMA 21 Line */}
                      {showEMA && (
                        <polyline
                          points={candles.map((c, i) => c.ema21 > 0 ? `${xScale(i)},${yScale(c.ema21)}` : null).filter(Boolean).join(' ')}
                          fill="none"
                          stroke="#f59e0b"
                          strokeWidth="1.2"
                          strokeOpacity={0.9}
                        />
                      )}

                      {/* 200 EMA Line */}
                      {showEMA200 && (
                        <polyline
                          points={candles.map((c, i) => c.ema200 > 0 ? `${xScale(i)},${yScale(c.ema200)}` : null).filter(Boolean).join(' ')}
                          fill="none"
                          stroke="#a855f7"
                          strokeWidth="1.4"
                          strokeDasharray="4 2"
                        />
                      )}

                      {/* Supertrend Stepped Line */}
                      {showSupertrend && candles.map((c, i) => {
                        if (i === 0 || !c.supertrend) return null;
                        const prev = candles[i - 1];
                        const x1 = xScale(i - 1);
                        const x2 = xScale(i);
                        const y1 = yScale(prev.supertrend);
                        const y2 = yScale(c.supertrend);
                        const stroke = c.supertrend_dir === 1 ? '#10b981' : '#f43f5e';
                        return (
                          <g key={`st-${i}`}>
                            <line x1={x1} y1={y1} x2={x2} y2={y1} stroke={stroke} strokeWidth="1.6" />
                            <line x1={x2} y1={y1} x2={x2} y2={y2} stroke={stroke} strokeWidth="1.6" />
                          </g>
                        );
                      })}

                      {/* Candlestick Bars */}
                      {candles.map((c, i) => {
                        const x = xScale(i);
                        const yOpen = yScale(c.open);
                        const yClose = yScale(c.close);
                        const yHigh = yScale(c.high);
                        const yLow = yScale(c.low);
                        const isUp = c.close >= c.open;
                        const color = isUp ? '#10b981' : '#f43f5e';
                        const bodyY = Math.min(yOpen, yClose);
                        const bodyH = Math.max(Math.abs(yClose - yOpen), 1.2);

                        return (
                          <g key={i}>
                            {/* Candle Wick */}
                            <line x1={x} y1={yHigh} x2={x} y2={yLow} stroke={color} strokeWidth="1.2" strokeLinecap="round" />
                            {/* Candle Body */}
                            <rect
                              x={x - candleWidth / 2}
                              y={bodyY}
                              width={candleWidth}
                              height={bodyH}
                              fill={color}
                              rx={0.5}
                            />
                          </g>
                        );
                      })}

                      {/* Visual Trade Execution Bracket (Entry / Stop / Targets) */}
                      {showBracket && data?.battle_plan?.entry_price && (() => {
                        const bp = data.battle_plan;
                        const yEntry = yScale(bp.entry_price);
                        const yStop = yScale(bp.stop_loss);
                        const yT1 = yScale(bp.target_1);
                        const yT2 = yScale(bp.target_2);
                        const rectW = chartWidth - padding.left - padding.right;

                        return (
                          <g>
                            {/* Shaded Profit Zone */}
                            <rect
                              x={padding.left}
                              y={Math.min(yEntry, yT2)}
                              width={rectW}
                              height={Math.max(Math.abs(yT2 - yEntry), 2)}
                              fill="#10b981"
                              fillOpacity={0.06}
                            />
                            {/* Shaded Risk Zone */}
                            <rect
                              x={padding.left}
                              y={Math.min(yEntry, yStop)}
                              width={rectW}
                              height={Math.max(Math.abs(yStop - yEntry), 2)}
                              fill="#f43f5e"
                              fillOpacity={0.07}
                            />

                            {/* Entry Line */}
                            <line x1={padding.left} y1={yEntry} x2={chartWidth - padding.right} y2={yEntry} stroke="#22d3ee" strokeWidth="1.2" strokeDasharray="4 3" />
                            <text x={padding.left + 6} y={yEntry - 3} fill="#22d3ee" fontSize="8" fontFamily="monospace" fontWeight="bold">
                              ENTRY {currSym}{Number(bp.entry_price).toFixed(2)}
                            </text>

                            {/* Hard Stop Line */}
                            <line x1={padding.left} y1={yStop} x2={chartWidth - padding.right} y2={yStop} stroke="#f43f5e" strokeWidth="1.2" strokeDasharray="4 3" />
                            <text x={padding.left + 6} y={yStop + 9} fill="#f43f5e" fontSize="8" fontFamily="monospace" fontWeight="bold">
                              STOP {currSym}{Number(bp.stop_loss).toFixed(2)}
                            </text>

                            {/* Target 1 Line */}
                            <line x1={padding.left} y1={yT1} x2={chartWidth - padding.right} y2={yT1} stroke="#10b981" strokeWidth="1" strokeDasharray="3 3" />
                            <text x={chartWidth - padding.right - 6} y={yT1 - 3} fill="#10b981" fontSize="8" fontFamily="monospace" textAnchor="end" fontWeight="bold">
                              T1 (1.5R) {currSym}{Number(bp.target_1).toFixed(2)}
                            </text>

                            {/* Target 2 Line */}
                            <line x1={padding.left} y1={yT2} x2={chartWidth - padding.right} y2={yT2} stroke="#c084fc" strokeWidth="1.2" strokeDasharray="4 2" />
                            <text x={chartWidth - padding.right - 6} y={yT2 - 3} fill="#c084fc" fontSize="8" fontFamily="monospace" textAnchor="end" fontWeight="bold">
                              T2 (2.5R) {currSym}{Number(bp.target_2).toFixed(2)}
                            </text>

                            {/* R:R Badge at right margin */}
                            <rect x={chartWidth - padding.right + 2} y={yEntry - 7} width={padding.right - 4} height={14} rx={3} fill="#0b0f17" stroke="#22d3ee" strokeWidth="0.8" />
                            <text x={chartWidth - padding.right + (padding.right - 4)/2} y={yEntry + 3} fill="#22d3ee" fontSize="7" fontFamily="monospace" textAnchor="middle" fontWeight="bold">
                              {bp.rr_ratio?.split(' ')[0] || '1:2.0'}
                            </text>
                          </g>
                        );
                      })()}

                      {/* Price Alert Target Overlay */}
                      {alertPrice && !isNaN(parseFloat(alertPrice)) && (() => {
                        const ap = parseFloat(alertPrice);
                        const yA = yScale(ap);
                        const isTriggered = alertTriggered;
                        const alertColor = isTriggered ? '#f43f5e' : '#f59e0b';
                        return (
                          <g>
                            <line x1={padding.left} y1={yA} x2={chartWidth - padding.right} y2={yA} stroke={alertColor} strokeWidth="1.2" strokeDasharray="4 3" />
                            <text x={padding.left + 6} y={yA - 3} fill={alertColor} fontSize="8" fontFamily="monospace" fontWeight="bold">
                              🔔 ALERT: {currSym}{ap.toFixed(2)} {isTriggered ? '(TRIGGERED!)' : ''}
                            </text>
                          </g>
                        );
                      })()}

                      {/* Interactive Crosshair */}
                      {hoveredX !== null && hoveredY !== null && (
                        <g>
                          <line x1={hoveredX} y1={padding.top} x2={hoveredX} y2={chartHeight - padding.bottom} stroke="#94a3b8" strokeWidth="0.8" strokeDasharray="3 3" />
                          <line x1={padding.left} y1={hoveredY} x2={chartWidth - padding.right} y2={hoveredY} stroke="#94a3b8" strokeWidth="0.8" strokeDasharray="3 3" />
                          {(() => {
                            const innerH = chartHeight - padding.top - padding.bottom;
                            const pVal = priceMax - ((hoveredY - padding.top) / innerH) * (priceMax - priceMin);
                            return (
                              <g>
                                <rect x={chartWidth - padding.right + 2} y={hoveredY - 7} width={padding.right - 4} height={14} rx={3} fill="#0f172a" stroke="#38bdf8" strokeWidth="1" />
                                <text x={chartWidth - padding.right + (padding.right - 4) / 2} y={hoveredY + 3} fill="#38bdf8" fontSize="8" fontFamily="monospace" textAnchor="middle" fontWeight="bold">
                                  {pVal.toFixed(2)}
                                </text>
                              </g>
                            );
                          })()}
                        </g>
                      )}

                      {/* X-Axis Time Labels */}
                      {candles.filter((_, i) => i % Math.max(1, Math.floor(candles.length / 6)) === 0).map((c, idx) => (
                        <text
                          key={idx}
                          x={xScale(candles.indexOf(c))}
                          y={chartHeight - 12}
                          fill="#64748b"
                          fontSize="8.5"
                          fontFamily="monospace"
                          textAnchor="middle"
                        >
                          {c.time}
                        </text>
                      ))}
                    </svg>
                  )}
                </div>

                {/* Sub-Chart Selector & Dedicated Canvas */}
                <div className="pt-2 border-t border-white/[0.06] space-y-2">
                  <div className="flex items-center justify-between gap-2 overflow-x-auto pb-1 scrollbar-none">
                    <div className="flex items-center gap-1">
                      {SUB_CHARTS.map((sc) => (
                        <button
                          key={sc.id}
                          onClick={() => setActiveSubChart(sc.id)}
                          className={`px-2.5 py-1 rounded-xl text-xs font-mono font-semibold transition ${
                            activeSubChart === sc.id
                              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm font-bold'
                              : 'text-slate-400 hover:text-slate-200 bg-[#070a10]'
                          }`}
                        >
                          {sc.label}
                        </button>
                      ))}
                    </div>
                    <InfoBadge infoKey={activeSubChart === 'cvd' ? 'order_flow_delta' : activeSubChart === 'volume' ? 'order_flow_delta' : activeSubChart === 'macd' ? 'macd_cross' : 'rsi'} />
                  </div>

                  {/* Sub-Chart SVG Container */}
                  <div className="h-28 w-full bg-[#070a10] rounded-xl border border-white/[0.06] overflow-hidden p-1">
                    {/* 1. Volume & RVOL */}
                    {activeSubChart === 'volume' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const maxVol = Math.max(...candles.map(c => c.volume || 0), 1);
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const volVal = activeCandle?.volume || 0;
                          const rvolVal = activeCandle?.rvol || 1.0;
                          const isSpikeActive = rvolVal >= 2.0;
                          const smaPoints = candles.map((c, i) => c.vol_sma > 0 ? `${xScale(i)},${Math.max(15, 100 - (c.vol_sma / maxVol) * 85)}` : null).filter(Boolean).join(' ');

                          return (
                            <>
                              <text x={padding.left + 4} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace">
                                VOL: <tspan fill="#38bdf8" fontWeight="bold">{formatIndianVolume(volVal)}</tspan> | RVOL: <tspan fill={isSpikeActive ? '#f59e0b' : '#94a3b8'} fontWeight="bold">{Number(rvolVal).toFixed(2)}x</tspan>
                                {isSpikeActive && <tspan fill="#f59e0b" fontWeight="bold"> ⚡ HIGH VOL SPIKE</tspan>}
                              </text>
                              {candles.map((c, i) => {
                                const isUp = c.close >= c.open;
                                const h = Math.max(((c.volume || 0) / maxVol) * 85, 2);
                                const isSpike = c.rvol && c.rvol >= 2.0;
                                return (
                                  <rect
                                    key={i}
                                    x={xScale(i) - candleWidth / 2}
                                    y={100 - h}
                                    width={candleWidth}
                                    height={h}
                                    fill={isSpike ? '#f59e0b' : isUp ? '#10b981' : '#f43f5e'}
                                    fillOpacity={isSpike ? 0.9 : 0.65}
                                    rx={0.5}
                                  />
                                );
                              })}
                              {smaPoints && (
                                <polyline
                                  points={smaPoints}
                                  fill="none"
                                  stroke="#cbd5e1"
                                  strokeWidth="1"
                                  strokeDasharray="2 2"
                                  strokeOpacity={0.6}
                                />
                              )}
                            </>
                          );
                        })()}
                      </svg>
                    )}

                    {/* 2. RSI (14) */}
                    {activeSubChart === 'rsi' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const activeRsi = (activeCandle?.rsi !== undefined && activeCandle?.rsi !== null) ? activeCandle.rsi : 50;
                          const rsiPoints = candles.map((c, i) => (typeof c.rsi === 'number' && !isNaN(c.rsi)) ? `${xScale(i)},${Math.max(4, Math.min(96, 100 - (c.rsi / 100) * 100))}` : null).filter(Boolean).join(' ');

                          return (
                            <>
                              <rect x={padding.left} y={10} width={chartWidth - padding.left - padding.right} height={20} fill="#f43f5e" fillOpacity={0.04} />
                              <line x1={padding.left} y1={30} x2={chartWidth - padding.right} y2={30} stroke="#f43f5e" strokeDasharray="3 3" strokeOpacity={0.6} />
                              <text x={padding.left + 4} y={26} fill="#f43f5e" fontSize="8" fontFamily="monospace" fontWeight="bold">OB 70</text>
                              <line x1={padding.left} y1={50} x2={chartWidth - padding.right} y2={50} stroke="#475569" strokeDasharray="2 2" strokeOpacity={0.4} />
                              <line x1={padding.left} y1={70} x2={chartWidth - padding.right} y2={70} stroke="#10b981" strokeDasharray="3 3" strokeOpacity={0.6} />
                              <text x={padding.left + 4} y={82} fill="#10b981" fontSize="8" fontFamily="monospace" fontWeight="bold">OS 30</text>

                              <text x={chartWidth - padding.right - 10} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">
                                RSI (14): <tspan fill={activeRsi >= 70 ? '#f43f5e' : activeRsi <= 30 ? '#10b981' : '#38bdf8'} fontWeight="bold">{Number(activeRsi).toFixed(1)}</tspan>
                                {activeRsi >= 70 ? ' (Overbought)' : activeRsi <= 30 ? ' (Oversold)' : ' (Neutral)'}
                              </text>

                              {rsiPoints && (
                                <polyline
                                  points={rsiPoints}
                                  fill="none"
                                  stroke="#38bdf8"
                                  strokeWidth="1.5"
                                />
                              )}
                            </>
                          );
                        })()}
                      </svg>
                    )}

                    {/* 3. CVD (Cumulative Volume Delta) */}
                    {activeSubChart === 'cvd' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const deltas = candles.map(c => c.cum_delta || 0);
                          const maxDelta = Math.max(...deltas.map(Math.abs), 1);
                          const zeroY = 50;
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const curDelta = activeCandle?.cum_delta || 0;

                          return (
                            <>
                              <line x1={padding.left} y1={zeroY} x2={chartWidth - padding.right} y2={zeroY} stroke="#475569" strokeDasharray="2 2" />
                              <text x={padding.left + 4} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace">Cumulative Volume Delta</text>
                              <text x={chartWidth - padding.right - 10} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">
                                Delta: <tspan fill={curDelta >= 0 ? '#10b981' : '#f43f5e'} fontWeight="bold">{formatIndianVolume(curDelta)}</tspan>
                              </text>
                              {candles.map((c, i) => {
                                const d = c.cum_delta || 0;
                                const h = (Math.abs(d) / maxDelta) * 40;
                                const isPos = d >= 0;
                                const y = isPos ? zeroY - h : zeroY;
                                return (
                                  <rect
                                    key={i}
                                    x={xScale(i) - candleWidth / 2}
                                    y={y}
                                    width={candleWidth}
                                    height={Math.max(h, 1)}
                                    fill={isPos ? '#10b981' : '#f43f5e'}
                                    fillOpacity={0.7}
                                    rx={0.5}
                                  />
                                );
                              })}
                            </>
                          );
                        })()}
                      </svg>
                    )}

                    {/* 4. MACD (12, 26, 9) */}
                    {activeSubChart === 'macd' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const maxHist = Math.max(
                            ...candles.map(c => Math.max(
                              Math.abs(c.macd_histogram || 0),
                              Math.abs(c.macd || 0),
                              Math.abs(c.macd_signal || 0)
                            )),
                            0.1
                          );
                          const zeroY = 50;
                          const macdY = (v) => zeroY - (v / maxHist) * 40;
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const mVal = activeCandle?.macd ?? 0;
                          const sVal = activeCandle?.macd_signal ?? 0;
                          const hVal = activeCandle?.macd_histogram ?? 0;

                          const macdLinePoints = candles.map((c, i) => (typeof c.macd === 'number' && !isNaN(c.macd)) ? `${xScale(i)},${macdY(c.macd)}` : null).filter(Boolean).join(' ');
                          const sigLinePoints = candles.map((c, i) => (typeof c.macd_signal === 'number' && !isNaN(c.macd_signal)) ? `${xScale(i)},${macdY(c.macd_signal)}` : null).filter(Boolean).join(' ');

                          return (
                            <>
                              <line x1={padding.left} y1={zeroY} x2={chartWidth - padding.right} y2={zeroY} stroke="#475569" strokeDasharray="2 2" />
                              <text x={padding.left + 4} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace">MACD (12,26,9)</text>
                              <text x={chartWidth - padding.right - 10} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">
                                MACD: <tspan fill="#38bdf8" fontWeight="bold">{Number(mVal).toFixed(2)}</tspan> | Sig: <tspan fill="#f59e0b" fontWeight="bold">{Number(sVal).toFixed(2)}</tspan> | Hist: <tspan fill={hVal >= 0 ? '#10b981' : '#f43f5e'} fontWeight="bold">{Number(hVal).toFixed(2)}</tspan>
                              </text>
                              {candles.map((c, i) => {
                                const hist = c.macd_histogram || 0;
                                const barH = (Math.abs(hist) / maxHist) * 40;
                                const isPos = hist >= 0;
                                const y = isPos ? zeroY - barH : zeroY;
                                return (
                                  <rect
                                    key={i}
                                    x={xScale(i) - candleWidth / 2}
                                    y={y}
                                    width={candleWidth}
                                    height={Math.max(barH, 1)}
                                    fill={isPos ? '#10b981' : '#f43f5e'}
                                    fillOpacity={0.65}
                                  />
                                );
                              })}
                              {macdLinePoints && (
                                <polyline
                                  points={macdLinePoints}
                                  fill="none"
                                  stroke="#38bdf8"
                                  strokeWidth="1.4"
                                />
                              )}
                              {sigLinePoints && (
                                <polyline
                                  points={sigLinePoints}
                                  fill="none"
                                  stroke="#f59e0b"
                                  strokeWidth="1.2"
                                  strokeDasharray="2 2"
                                />
                              )}
                            </>
                          );
                        })()}
                      </svg>
                    )}

                    {/* 5. Stochastic (14, 3, 3) */}
                    {activeSubChart === 'stoch' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const kVal = activeCandle?.stoch_k ?? 50;
                          const dVal = activeCandle?.stoch_d ?? 50;

                          const stochKPoints = candles.map((c, i) => (typeof c.stoch_k === 'number' && !isNaN(c.stoch_k)) ? `${xScale(i)},${Math.max(4, Math.min(96, 100 - (c.stoch_k / 100) * 100))}` : null).filter(Boolean).join(' ');
                          const stochDPoints = candles.map((c, i) => (typeof c.stoch_d === 'number' && !isNaN(c.stoch_d)) ? `${xScale(i)},${Math.max(4, Math.min(96, 100 - (c.stoch_d / 100) * 100))}` : null).filter(Boolean).join(' ');

                          return (
                            <>
                              <rect x={padding.left} y={0} width={chartWidth - padding.left - padding.right} height={20} fill="#f43f5e" fillOpacity={0.04} />
                              <line x1={padding.left} y1={20} x2={chartWidth - padding.right} y2={20} stroke="#f43f5e" strokeDasharray="3 3" strokeOpacity={0.6} />
                              <text x={padding.left + 4} y={16} fill="#f43f5e" fontSize="8" fontFamily="monospace" fontWeight="bold">OB 80</text>
                              <rect x={padding.left} y={80} width={chartWidth - padding.left - padding.right} height={20} fill="#10b981" fillOpacity={0.04} />
                              <line x1={padding.left} y1={80} x2={chartWidth - padding.right} y2={80} stroke="#10b981" strokeDasharray="3 3" strokeOpacity={0.6} />
                              <text x={padding.left + 4} y={92} fill="#10b981" fontSize="8" fontFamily="monospace" fontWeight="bold">OS 20</text>

                              <text x={chartWidth - padding.right - 10} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace" textAnchor="end">
                                %K: <tspan fill="#22d3ee" fontWeight="bold">{Number(kVal).toFixed(1)}</tspan> | %D: <tspan fill="#f59e0b" fontWeight="bold">{Number(dVal).toFixed(1)}</tspan>
                              </text>

                              {stochKPoints && (
                                <polyline
                                  points={stochKPoints}
                                  fill="none"
                                  stroke="#22d3ee"
                                  strokeWidth="1.4"
                                />
                              )}
                              {stochDPoints && (
                                <polyline
                                  points={stochDPoints}
                                  fill="none"
                                  stroke="#f59e0b"
                                  strokeWidth="1.2"
                                  strokeDasharray="3 2"
                                />
                              )}
                            </>
                          );
                        })()}
                      </svg>
                    )}

                    {/* 6. ATR (14) Volatility */}
                    {activeSubChart === 'atr' && (
                      <svg viewBox={`0 0 ${chartWidth} 100`} className="w-full h-full cursor-crosshair select-none touch-none" onTouchStart={handleSubChartTouch} onTouchMove={handleSubChartTouch} onTouchEnd={handleChartTouchEnd} style={{ touchAction: "none" }}>
                        {(() => {
                          const atrs = candles.map(c => c.atr || 0);
                          const maxAtr = Math.max(...atrs, 1);
                          const lastCandle = candles[candles.length - 1];
                          const activeCandle = hoveredCandle || lastCandle;
                          const currentAtr = activeCandle?.atr || data?.atr || 0;
                          const atrPoints = candles.map((c, i) => (c.atr > 0 && !isNaN(c.atr)) ? `${xScale(i)},${Math.max(8, Math.min(96, 100 - (c.atr / maxAtr) * 85))}` : null).filter(Boolean).join(' ');

                          return (
                            <>
                              <text x={padding.left + 4} y={16} fill="#94a3b8" fontSize="8" fontFamily="monospace">
                                ATR(14) Volatility:{' '}
                                <tspan fill="#f59e0b" fontWeight="bold">{currSym}{Number(currentAtr).toFixed(2)}</tspan>{' '}
                                | Trailing Stop (1.5x): {currSym}{(Number(currentAtr) * 1.5).toFixed(2)}
                              </text>
                              {atrPoints && (
                                <polyline
                                  points={atrPoints}
                                  fill="none"
                                  stroke="#f59e0b"
                                  strokeWidth="1.6"
                                />
                              )}
                            </>
                          );
                        })()}
                      </svg>
                    )}
                  </div>
                </div>
              </div>

              {/* ── ACTIONABLE INTRADAY BATTLE PLAN CARD ── */}
              {data?.battle_plan?.entry_price && (
                <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-4 sm:p-5 backdrop-blur-md shadow-xl space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.06]">
                    <div className="flex items-center gap-3">
                      <div className="p-2.5 bg-gradient-to-tr from-cyan-500/20 to-purple-500/20 border border-cyan-500/30 rounded-2xl shadow-sm">
                        <Target className="w-5 h-5 text-cyan-400" />
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <h3 className="text-sm sm:text-base font-bold text-white tracking-wide">
                            Intraday Battle Plan: <span className="text-cyan-300">{data.battle_plan.setup_name}</span>
                          </h3>
                          <InfoBadge infoKey="intraday_battle_plan" />
                        </div>
                        <p className="text-xs text-slate-400 mt-0.5">
                          Institutional trigger, hard stop loss, and multi-tier profit targets
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={handleCopyPlan}
                        className="px-3 py-1.5 bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 rounded-xl text-xs font-semibold transition flex items-center gap-1.5 shadow-sm"
                      >
                        {planCopied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                        <span>{planCopied ? 'Copied!' : 'Copy Plan'}</span>
                      </button>

                      <button
                        onClick={() => setShowBracket(prev => !prev)}
                        className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition flex items-center gap-1.5 shadow-sm border ${
                          showBracket
                            ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                            : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
                        }`}
                      >
                        <Crosshair className="w-3.5 h-3.5" />
                        <span>{showBracket ? 'Bracket On' : 'Plot on Chart'}</span>
                      </button>

                      <button
                        onClick={() => {
                          setCalcEntry(data.battle_plan.entry_price?.toString() || '');
                          setCalcStop(data.battle_plan.stop_loss?.toString() || '');
                          setSidebarTab('calc');
                        }}
                        className="px-3 py-1.5 bg-purple-500/15 hover:bg-purple-500/25 text-purple-300 border border-purple-500/30 rounded-xl text-xs font-semibold transition flex items-center gap-1.5 shadow-sm"
                      >
                        <Scale className="w-3.5 h-3.5" />
                        <span>Calc Risk</span>
                      </button>
                    </div>
                  </div>

                  {/* 4 Execution Pods */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 sm:gap-3 text-xs font-mono">
                    {/* Entry */}
                    <div className="p-3 bg-[#070a10] border border-cyan-500/30 rounded-xl shadow-sm">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-cyan-400 font-bold font-sans uppercase tracking-wider">ENTRY TRIGGER</span>
                        <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                      </div>
                      <span className="text-lg font-bold text-white block mt-1 tabular-nums">{currSym}{Number(data.battle_plan.entry_price).toFixed(2)}</span>
                      <p className="text-[10px] text-slate-400 mt-0.5 font-sans truncate">{data.battle_plan.trigger_rule}</p>
                    </div>

                    {/* Stop Loss */}
                    <div className="p-3 bg-[#070a10] border border-rose-500/40 rounded-xl shadow-sm">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-rose-400 font-bold font-sans uppercase tracking-wider">HARD STOP</span>
                        <span className="w-2 h-2 rounded-full bg-rose-400" />
                      </div>
                      <span className="text-lg font-bold text-rose-400 block mt-1 tabular-nums">{currSym}{Number(data.battle_plan.stop_loss).toFixed(2)}</span>
                      <p className="text-[10px] text-slate-400 mt-0.5 font-sans">Risk: {currSym}{Number(data.battle_plan.risk_per_share || 0).toFixed(2)}/sh</p>
                    </div>

                    {/* Target 1 */}
                    <div className="p-3 bg-[#070a10] border border-emerald-500/40 rounded-xl shadow-sm">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-emerald-400 font-bold font-sans uppercase tracking-wider">TARGET 1 (1.5R)</span>
                        <span className="w-2 h-2 rounded-full bg-emerald-400" />
                      </div>
                      <span className="text-lg font-bold text-emerald-400 block mt-1 tabular-nums">{currSym}{Number(data.battle_plan.target_1).toFixed(2)}</span>
                      <p className="text-[10px] text-slate-400 mt-0.5 font-sans">Scale out 50% &amp; trail</p>
                    </div>

                    {/* Target 2 */}
                    <div className="p-3 bg-[#070a10] border border-purple-500/40 rounded-xl shadow-sm">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] text-purple-400 font-bold font-sans uppercase tracking-wider">TARGET 2 (2.5R)</span>
                        <span className="w-2 h-2 rounded-full bg-purple-400" />
                      </div>
                      <span className="text-lg font-bold text-purple-300 block mt-1 tabular-nums">{currSym}{Number(data.battle_plan.target_2).toFixed(2)}</span>
                      <p className="text-[10px] text-slate-400 mt-0.5 font-sans">Full runner target</p>
                    </div>
                  </div>

                  {/* R:R Roadmap Strip */}
                  <div className="pt-2 border-t border-white/[0.06] flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <span className="text-rose-400 font-semibold">🛑 Stop: {currSym}{Number(data.battle_plan.stop_loss).toFixed(2)}</span>
                    <div className="flex-1 mx-3 h-1.5 bg-slate-800 rounded-full overflow-hidden flex">
                      <div className="w-1/4 bg-rose-500/60" />
                      <div className="w-2/4 bg-emerald-500/60" />
                      <div className="w-1/4 bg-purple-500/60" />
                    </div>
                    <span className="text-purple-300 font-semibold">⚖️ {data.battle_plan.rr_ratio || '1:2.0'}</span>
                    <span className="text-emerald-400 font-semibold ml-3">🎯 T2: {currSym}{Number(data.battle_plan.target_2).toFixed(2)}</span>
                  </div>
                </div>
              )}

              {/* ── TRADER'S SCRATCHPAD DRAWER (Collapsible) ── */}
              {scratchpadOpen && (
                <div className="bg-[#0b0f17]/90 border border-amber-500/30 rounded-2xl p-4 sm:p-5 backdrop-blur-md shadow-xl space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-white/[0.06]">
                    <div className="flex items-center gap-2">
                      <div className="w-7 h-7 rounded-lg bg-amber-500/15 border border-amber-500/30 flex items-center justify-center">
                        <Edit3 className="w-3.5 h-3.5 text-amber-400" />
                      </div>
                      <div>
                        <h4 className="text-xs sm:text-sm font-bold text-white">Execution Scratchpad &amp; Journal</h4>
                        <p className="text-[11px] text-slate-400">Saved per ticker in your local browser storage</p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={addTimestampToNotes}
                        className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-lg text-xs font-mono transition"
                        title="Insert current session timestamp"
                      >
                        + Timestamp
                      </button>

                      <button
                        onClick={() => {
                          navigator.clipboard.writeText(notes);
                          setNotesCopied(true);
                          setTimeout(() => setNotesCopied(false), 2000);
                        }}
                        className="px-2.5 py-1 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-lg text-xs transition flex items-center gap-1"
                      >
                        {notesCopied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                        <span>{notesCopied ? 'Copied' : 'Copy'}</span>
                      </button>

                      {clearNotesConfirm ? (
                        <div className="flex items-center gap-1">
                          <button
                            onClick={() => {
                              setNotes('');
                              if (typeof window !== 'undefined') localStorage.removeItem('stockiq_intraday_notes_' + ticker);
                              setClearNotesConfirm(false);
                            }}
                            className="px-2 py-1 bg-rose-600 hover:bg-rose-500 text-white rounded-lg text-xs font-bold transition"
                          >
                            Confirm
                          </button>
                          <button
                            onClick={() => setClearNotesConfirm(false)}
                            className="px-2 py-1 bg-slate-800 text-slate-400 rounded-lg text-xs"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          onClick={() => setClearNotesConfirm(true)}
                          className="p-1 text-slate-500 hover:text-rose-400 transition"
                          title="Clear scratchpad"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Discipline Chips */}
                  <div className="flex items-center gap-1.5 flex-wrap text-[10px] font-mono">
                    <span className="text-slate-500 font-sans">Quick Tags:</span>
                    {[
                      '#WaitedForCandleClose',
                      '#FollowedRR1:2',
                      '#RiskCapped1%',
                      '#NoRevengeTrade',
                      '#VWAPConfirmed',
                      '#TrailedStopAtT1'
                    ].map(tag => (
                      <button
                        key={tag}
                        onClick={() => addTemplateTag(tag)}
                        className="px-2 py-0.5 rounded-md bg-slate-900 border border-white/[0.06] text-amber-300 hover:bg-amber-500/15 transition"
                      >
                        {tag}
                      </button>
                    ))}
                  </div>

                  <textarea
                    value={notes}
                    onChange={handleNotesChange}
                    rows={4}
                    placeholder="Document your setup thesis, execution triggers, emotional state, or discipline tags..."
                    className="w-full bg-[#070a10] border border-white/[0.08] focus:border-amber-500/50 rounded-xl p-3 text-xs sm:text-sm font-mono text-white placeholder-slate-600 focus:outline-none focus:ring-1 focus:ring-amber-500/50 transition resize-none leading-relaxed"
                  />

                  <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
                    <span>{notes.length} characters</span>
                    <span>{notesSaved ? <span className="text-emerald-400 font-semibold">Auto-saved to disk</span> : 'Saved locally'}</span>
                  </div>
                </div>
              )}
            </div>

            {/* ── RIGHT DESK: TABBED MICROSTRUCTURE DECK (4 Spans) ── */}
            <div className="xl:col-span-4 space-y-4">
              <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-3 sm:p-4 backdrop-blur-md shadow-xl flex flex-col justify-between">
                
                {/* Microstructure Tabs Navigation */}
                <div className="flex items-center gap-1 overflow-x-auto pb-2 border-b border-white/[0.06] scrollbar-none text-xs">
                  {[
                    { id: 'pivots', label: 'Pivots & CPR' },
                    { id: 'signals', label: 'Quant Checklist' },
                    { id: 'flow', label: 'Order Flow & DOM' },
                    { id: 'options', label: 'Options & OI' },
                    { id: 'calc', label: 'Sizing & Risk' },
                    { id: 'confluence', label: 'MTF Matrix' },
                    { id: 'log', label: `Trades (${tradeLog.length})` },
                  ].map(tab => (
                    <button
                      key={tab.id}
                      onClick={() => setSidebarTab(tab.id)}
                      className={`px-2.5 py-1.5 rounded-xl font-semibold text-xs whitespace-nowrap transition ${
                        sidebarTab === tab.id
                          ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-bold shadow-sm'
                          : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                {/* Tab 1: Pivots, CPR & Confluence */}
                {sidebarTab === 'pivots' && (
                  <div className="pt-3 space-y-3">
                    {/* CPR Card */}
                    {data?.pivots?.cpr && (
                      <div className="p-3 rounded-xl bg-[#070a10] border border-indigo-500/30 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-indigo-300 flex items-center gap-1.5">
                            <Layers className="w-3.5 h-3.5 text-indigo-400" />
                            Central Pivot Range (CPR)
                          </span>
                          <span className={`text-[9px] font-bold px-2 py-0.5 rounded-full font-mono uppercase border ${
                            data.pivots.cpr.classification === 'NARROW'
                              ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                              : data.pivots.cpr.classification === 'WIDE'
                              ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                              : 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                          }`}>
                            {data.pivots.cpr.classification} ({data.pivots.cpr.width_pct}%)
                          </span>
                        </div>

                        <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs tabular-nums">
                          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                            <span className="text-[9px] text-slate-500 uppercase block font-bold">TC (Top)</span>
                            <span className="text-slate-200 font-bold">{currSym}{Number(data.pivots.cpr.top || data.pivots.cpr.tc).toFixed(2)}</span>
                          </div>
                          <div className="p-2 rounded-lg bg-indigo-950/40 border border-indigo-500/40">
                            <span className="text-[9px] text-indigo-400 uppercase block font-bold">Pivot (P)</span>
                            <span className="text-indigo-200 font-black">{currSym}{Number(data.pivots.cpr.pivot).toFixed(2)}</span>
                          </div>
                          <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                            <span className="text-[9px] text-slate-500 uppercase block font-bold">BC (Bottom)</span>
                            <span className="text-slate-200 font-bold">{currSym}{Number(data.pivots.cpr.bottom || data.pivots.cpr.bc).toFixed(2)}</span>
                          </div>
                        </div>

                        <p className="text-[11px] text-slate-400 leading-snug font-sans">
                          {data.pivots.cpr.description}
                        </p>
                      </div>
                    )}

                    {/* Institutional Confluence Clusters */}
                    {data?.pivots?.confluence_clusters?.length > 0 && (
                      <div className="p-3 rounded-xl bg-[#070a10] border border-purple-500/30 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-purple-300 flex items-center gap-1.5">
                            <Sparkles className="w-3.5 h-3.5 text-purple-400" />
                            Level Confluence Clusters
                          </span>
                          <span className="text-[9px] font-mono font-bold px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/40">
                            {data.pivots.confluence_clusters.length} ZONES
                          </span>
                        </div>
                        <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1 scrollbar-thin">
                          {data.pivots.confluence_clusters.slice(0, 4).map((c, idx) => (
                            <div key={idx} className="p-2 rounded-lg bg-slate-950 border border-white/[0.06] flex items-center justify-between text-xs font-mono">
                              <div>
                                <span className="font-bold text-white block">{c.label}</span>
                                <span className={`text-[9px] font-bold ${c.zone_type.includes('RESISTANCE') ? 'text-rose-400' : 'text-emerald-400'}`}>
                                  {c.zone_type}
                                </span>
                              </div>
                              <span className="font-bold text-cyan-300 tabular-nums">
                                {currSym}{c.avg_price}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Camarilla Equation Levels */}
                    {data?.pivots?.camarilla && (
                      <div className="p-3 rounded-xl bg-[#070a10] border border-white/[0.08] space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-bold text-white uppercase tracking-wider">Camarilla Equation</span>
                          <span className="text-[10px] text-slate-500 font-mono">Mean-Reversion Model</span>
                        </div>
                        <div className="space-y-1 font-mono text-xs tabular-nums">
                          <div className="flex items-center justify-between p-1.5 rounded-lg bg-rose-500/10 border border-rose-500/20 text-rose-300">
                            <span>H4 (Long Breakout)</span>
                            <span className="font-bold">{currSym}{Number(data.pivots.camarilla.h4).toFixed(2)}</span>
                          </div>
                          <div className="flex items-center justify-between p-1.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-300">
                            <span>H3 (Short Reversal)</span>
                            <span className="font-bold">{currSym}{Number(data.pivots.camarilla.h3).toFixed(2)}</span>
                          </div>
                          <div className="flex items-center justify-between p-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300">
                            <span>Floor Pivot (P)</span>
                            <span className="font-bold">{currSym}{Number(data.pivots.floor?.p || data.pivots.cpr?.pivot || 0).toFixed(2)}</span>
                          </div>
                          <div className="flex items-center justify-between p-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-300">
                            <span>L3 (Long Reversal)</span>
                            <span className="font-bold">{currSym}{Number(data.pivots.camarilla.l3).toFixed(2)}</span>
                          </div>
                          <div className="flex items-center justify-between p-1.5 rounded-lg bg-cyan-500/10 border border-cyan-500/20 text-cyan-300">
                            <span>L4 (Short Breakdown)</span>
                            <span className="font-bold">{currSym}{Number(data.pivots.camarilla.l4).toFixed(2)}</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Tab 2: Quant Checklist */}
                {sidebarTab === 'signals' && (
                  <div className="pt-3 space-y-3">
                    <div className="p-3 bg-[#070a10] rounded-xl border border-white/[0.08] space-y-2">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Total Score:</span>
                        <span className={`font-black text-sm ${(data?.signals?.quant_score || 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {(data?.signals?.quant_score || 0) >= 0 ? '+' : ''}{data?.signals?.quant_score || 0} / 100
                        </span>
                      </div>
                      <div className="w-full bg-slate-900 h-2 rounded-full overflow-hidden border border-slate-800">
                        <div
                          className={`h-full transition-all duration-500 ${(data?.signals?.quant_score || 0) >= 0 ? 'bg-emerald-400' : 'bg-rose-400'}`}
                          style={{ width: `${Math.min(100, Math.abs(data?.signals?.quant_score || 0))}%` }}
                        />
                      </div>
                      <p className="text-[11px] text-slate-400 font-sans">
                        {data?.signals?.extension_desc || 'Price is within expected standard volatility boundaries.'}
                      </p>
                    </div>

                    <div className="space-y-1.5">
                      {data?.signals?.checklist?.map((item, idx) => {
                        const isBull = item.status === 'BULLISH';
                        const isBear = item.status === 'BEARISH';
                        return (
                          <div key={idx} className="p-2 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-start gap-2.5">
                            <div className="mt-0.5">
                              {isBull ? <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" /> :
                               isBear ? <XCircle className="w-4 h-4 text-rose-400 shrink-0" /> :
                               <MinusCircle className="w-4 h-4 text-amber-400 shrink-0" />}
                            </div>
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center justify-between">
                                <span className="font-bold text-xs text-white truncate">{item.factor}</span>
                                <span className={`text-[9px] font-bold px-1.5 py-0.2 rounded border font-mono ${
                                  isBull ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' :
                                  isBear ? 'bg-rose-500/15 text-rose-400 border-rose-500/30' :
                                  'bg-amber-500/15 text-amber-400 border-amber-500/30'
                                }`}>
                                  {item.status}
                                </span>
                              </div>
                              <p className="text-[11px] text-slate-400 mt-0.5 leading-snug">{item.desc}</p>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Tab 3: Order Flow & DOM */}
                {sidebarTab === 'flow' && (
                  <div className="pt-3 space-y-3">
                    {/* Pressure Meter */}
                    <div className="p-3 bg-[#070a10] rounded-xl border border-white/[0.08] space-y-2.5">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 font-bold">
                          Buyers: {data?.order_flow?.buy_pressure_pct ?? 50}%
                        </span>
                        <span className="px-2 py-0.5 rounded bg-rose-500/15 text-rose-400 font-bold">
                          Sellers: {data?.order_flow?.sell_pressure_pct ?? 50}%
                        </span>
                      </div>

                      <div className="w-full bg-slate-900 h-2.5 rounded-full overflow-hidden flex border border-slate-800">
                        <div
                          className="bg-gradient-to-r from-emerald-600 to-emerald-400 h-full transition-all duration-500"
                          style={{ width: `${data?.order_flow?.buy_pressure_pct ?? 50}%` }}
                        />
                        <div
                          className="bg-gradient-to-r from-rose-500 to-rose-600 h-full transition-all duration-500"
                          style={{ width: `${data?.order_flow?.sell_pressure_pct ?? 50}%` }}
                        />
                      </div>

                      <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono tabular-nums">
                        <span>Net Delta: <strong className={(data?.order_flow?.net_delta ?? 0) >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                          {(data?.order_flow?.net_delta ?? 0) >= 0 ? '+' : ''}{(data?.order_flow?.net_delta ?? 0).toLocaleString()}
                        </strong></span>
                        <span>Vol: <strong className="text-white">{Number(data?.volume || 0).toLocaleString()}</strong></span>
                      </div>
                    </div>

                    {/* Level 2 DOM (Modeled) */}
                    <div className="p-3 bg-[#070a10] rounded-xl border border-white/[0.08] space-y-2">
                      <div className="flex items-center justify-between text-[10px] font-mono">
                        <span className="text-slate-400 uppercase font-bold tracking-wider">
                          Level 2 Depth of Market (DOM)
                        </span>
                        <span className="text-[9px] px-1.5 py-0.5 rounded bg-cyan-500/10 text-cyan-400 border border-cyan-500/25">
                          MODELED L2 BOOK
                        </span>
                      </div>

                      {(() => {
                        const price = data.current_price || 100;
                        const tick = Math.max(0.05, Math.round(price * 0.00025 * 20) / 20);
                        const buyPct = (data?.order_flow?.buy_pressure_pct ?? 50) / 100;
                        const sellPct = (data?.order_flow?.sell_pressure_pct ?? 50) / 100;
                        const baseVol = Math.max(100, Math.round((data?.volume || 50000) / 180));

                        const bids = [
                          { orders: Math.max(1, Math.round(buyPct * 16)), qty: Math.round(baseVol * buyPct * 1.5), price: price - tick },
                          { orders: Math.max(1, Math.round(buyPct * 28)), qty: Math.round(baseVol * buyPct * 2.4), price: price - tick * 2 },
                          { orders: Math.max(1, Math.round(buyPct * 42)), qty: Math.round(baseVol * buyPct * 3.1), price: price - tick * 3 },
                          { orders: Math.max(1, Math.round(buyPct * 22)), qty: Math.round(baseVol * buyPct * 1.9), price: price - tick * 4 },
                          { orders: Math.max(1, Math.round(buyPct * 10)), qty: Math.round(baseVol * buyPct * 1.1), price: price - tick * 5 },
                        ];
                        const asks = [
                          { price: price + tick, qty: Math.round(baseVol * sellPct * 1.4), orders: Math.max(1, Math.round(sellPct * 14)) },
                          { price: price + tick * 2, qty: Math.round(baseVol * sellPct * 2.6), orders: Math.max(1, Math.round(sellPct * 31)) },
                          { price: price + tick * 3, qty: Math.round(baseVol * sellPct * 3.4), orders: Math.max(1, Math.round(sellPct * 45)) },
                          { price: price + tick * 4, qty: Math.round(baseVol * sellPct * 1.8), orders: Math.max(1, Math.round(sellPct * 20)) },
                          { price: price + tick * 5, qty: Math.round(baseVol * sellPct * 0.9), orders: Math.max(1, Math.round(sellPct * 9)) },
                        ];

                        const totalBidQty = bids.reduce((s, b) => s + b.qty, 0);
                        const totalAskQty = asks.reduce((s, a) => s + a.qty, 0);
                        const totalBookQty = totalBidQty + totalAskQty || 1;
                        const maxQty = Math.max(...bids.map(b => b.qty), ...asks.map(a => a.qty), 1);
                        const spread = (asks[0].price - bids[0].price).toFixed(2);
                        const spreadPct = ((spread / price) * 100).toFixed(3);

                        return (
                          <div className="font-mono space-y-1">
                            <div className="grid grid-cols-6 text-[8.5px] text-slate-500 uppercase pb-1 border-b border-white/[0.06] font-bold">
                              <span className="text-left">Orders</span>
                              <span className="text-right">Qty</span>
                              <span className="text-right text-emerald-400">Bid</span>
                              <span className="text-left text-rose-400 pl-2">Ask</span>
                              <span className="text-right">Qty</span>
                              <span className="text-right">Orders</span>
                            </div>

                            {bids.map((b, idx) => {
                              const a = asks[idx];
                              const bDepth = Math.min(100, Math.round((b.qty / maxQty) * 100));
                              const aDepth = Math.min(100, Math.round((a.qty / maxQty) * 100));
                              return (
                                <div key={idx} className="grid grid-cols-6 items-center py-0.5 relative text-[9.5px]">
                                  <div className="absolute left-0 top-0 bottom-0 bg-emerald-500/10 pointer-events-none rounded-l" style={{ width: `${bDepth / 2}%` }} />
                                  <div className="absolute right-0 top-0 bottom-0 bg-rose-500/10 pointer-events-none rounded-r" style={{ width: `${aDepth / 2}%` }} />
                                  <span className="text-slate-500 text-left relative z-10">{b.orders}</span>
                                  <span className="text-slate-300 text-right relative z-10">{b.qty.toLocaleString()}</span>
                                  <span className="text-emerald-400 font-bold text-right relative z-10">{b.price.toFixed(2)}</span>
                                  <span className="text-rose-400 font-bold text-left pl-2 relative z-10">{a.price.toFixed(2)}</span>
                                  <span className="text-slate-300 text-right relative z-10">{a.qty.toLocaleString()}</span>
                                  <span className="text-slate-500 text-right relative z-10">{a.orders}</span>
                                </div>
                              );
                            })}

                            <div className="pt-1.5 border-t border-white/[0.06] flex items-center justify-between text-[10px]">
                              <div className="flex items-center gap-1">
                                <span className="text-emerald-400 font-bold">{totalBidQty.toLocaleString()}</span>
                                <span className="text-slate-500 text-[9px]">({Math.round((totalBidQty / totalBookQty) * 100)}%)</span>
                              </div>
                              <div className="text-slate-400 text-[9px]">
                                Spread: <strong className="text-amber-400">{currSym}{spread}</strong> ({spreadPct}%)
                              </div>
                              <div className="flex items-center gap-1">
                                <span className="text-rose-400 font-bold">{totalAskQty.toLocaleString()}</span>
                                <span className="text-slate-500 text-[9px]">({Math.round((totalAskQty / totalBookQty) * 100)}%)</span>
                              </div>
                            </div>
                          </div>
                        );
                      })()}
                    </div>
                  </div>
                )}

                {/* Tab 4: Options & OI */}
                {sidebarTab === 'options' && (
                  <div className="pt-3 space-y-3">
                    {pcrLoading ? (
                      <div className="h-40 flex items-center justify-center text-xs text-slate-400 gap-2">
                        <RefreshCw className="w-4 h-4 animate-spin text-cyan-400" />
                        <span>Fetching live options open interest...</span>
                      </div>
                    ) : pcrData && pcrData.available !== false ? (
                      (() => {
                        const pcrVal = pcrData.pcr_oi ?? pcrData.pcr ?? 1.0;
                        const topCall = pcrData.top_call_strikes?.[0];
                        const topPut = pcrData.top_put_strikes?.[0];
                        const callWallStrike = pcrData.call_wall_strike ?? topCall?.strike;
                        const callWallOi = pcrData.call_wall_oi ?? topCall?.oi ?? 0;
                        const putWallStrike = pcrData.put_wall_strike ?? topPut?.strike;
                        const putWallOi = pcrData.put_wall_oi ?? topPut?.oi ?? 0;
                        return (
                      <div className="space-y-3">
                        {/* PCR Banner */}
                        <div className="p-3 bg-[#070a10] rounded-xl border border-white/[0.08] space-y-2">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-300">Put-Call Ratio (PCR)</span>
                            <span className={`text-[10px] font-mono font-bold px-2 py-0.5 rounded border uppercase ${
                              pcrVal >= 1.1 ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' :
                              pcrVal <= 0.7 ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' :
                              'bg-amber-500/20 text-amber-300 border-amber-500/40'
                            }`}>
                              {pcrData.sentiment || 'NEUTRAL'} ({Number(pcrVal).toFixed(2)})
                            </span>
                          </div>

                          <div className="w-full bg-slate-900 h-2.5 rounded-full overflow-hidden flex border border-slate-800">
                            <div className="bg-rose-500 h-full" style={{ width: `${Math.round(((pcrData.call_oi || 1) / ((pcrData.call_oi || 1) + (pcrData.put_oi || 1))) * 100)}%` }} />
                            <div className="bg-emerald-500 h-full" style={{ width: `${Math.round(((pcrData.put_oi || 1) / ((pcrData.call_oi || 1) + (pcrData.put_oi || 1))) * 100)}%` }} />
                          </div>

                          <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                            <span className="text-rose-400">Calls: {Number(pcrData.call_oi || 0).toLocaleString()}</span>
                            <span className="text-emerald-400">Puts: {Number(pcrData.put_oi || 0).toLocaleString()}</span>
                          </div>
                        </div>

                        {/* Top Resistance / Support Walls */}
                        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                          <div className="p-2.5 rounded-xl bg-[#070a10] border border-rose-500/30">
                            <span className="text-[9px] text-rose-400 font-bold uppercase block">Call Wall (Resistance)</span>
                            <span className="text-sm font-bold text-white block mt-0.5">{currSym}{callWallStrike ?? '—'}</span>
                            <span className="text-[10px] text-slate-400 block mt-0.5">{Number(callWallOi).toLocaleString()} OI</span>
                          </div>
                          <div className="p-2.5 rounded-xl bg-[#070a10] border border-emerald-500/30">
                            <span className="text-[9px] text-emerald-400 font-bold uppercase block">Put Wall (Support)</span>
                            <span className="text-sm font-bold text-white block mt-0.5">{currSym}{putWallStrike ?? '—'}</span>
                            <span className="text-[10px] text-slate-400 block mt-0.5">{Number(putWallOi).toLocaleString()} OI</span>
                          </div>
                        </div>
                      </div>
                        );
                      })()
                    ) : (
                      <div className="p-4 text-center text-xs text-slate-500">
                        Options chain data not available for this instrument.
                      </div>
                    )}
                  </div>
                )}

                {/* Tab 5: Position Sizing & Real Friction */}
                {sidebarTab === 'calc' && (
                  <div className="pt-3 space-y-3">
                    {/* MIS / CNC Product Toggle */}
                    <div className="flex items-center bg-[#070a10] p-1 rounded-xl border border-white/[0.08]">
                      <button
                        onClick={() => setCalcProduct('MIS')}
                        className={`flex-1 py-1 rounded-lg text-xs font-bold transition flex items-center justify-center gap-1.5 ${
                          calcProduct === 'MIS'
                            ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        <span>MIS (Intraday 5x)</span>
                      </button>
                      <button
                        onClick={() => setCalcProduct('CNC')}
                        className={`flex-1 py-1 rounded-lg text-xs font-bold transition flex items-center justify-center gap-1.5 ${
                          calcProduct === 'CNC'
                            ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 shadow-sm'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        <span>CNC (Delivery 1x)</span>
                      </button>
                    </div>

                    {/* Inputs */}
                    <div className="space-y-2 text-xs">
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="text-slate-400 block mb-1 font-mono text-[10px]">CAPITAL ({currSym})</label>
                          <input
                            type="number"
                            value={calcCapital}
                            onChange={(e) => setCalcCapital(e.target.value)}
                            className="w-full bg-[#070a10] border border-white/[0.08] focus:border-cyan-500/50 rounded-xl px-2.5 py-1.5 text-xs font-mono text-white focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="text-slate-400 block mb-1 font-mono text-[10px]">RISK PER TRADE (%)</label>
                          <input
                            type="number"
                            step="0.1"
                            value={calcRiskPct}
                            onChange={(e) => setCalcRiskPct(e.target.value)}
                            className="w-full bg-[#070a10] border border-white/[0.08] focus:border-cyan-500/50 rounded-xl px-2.5 py-1.5 text-xs font-mono text-white focus:outline-none"
                          />
                        </div>
                      </div>

                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="text-slate-400 block mb-1 font-mono text-[10px]">ENTRY PRICE ({currSym})</label>
                          <input
                            type="number"
                            step="any"
                            value={calcEntry}
                            onChange={(e) => setCalcEntry(e.target.value)}
                            className="w-full bg-[#070a10] border border-white/[0.08] focus:border-cyan-500/50 rounded-xl px-2.5 py-1.5 text-xs font-mono text-white focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="text-slate-400 block mb-1 font-mono text-[10px]">STOP LOSS ({currSym})</label>
                          <input
                            type="number"
                            step="any"
                            value={calcStop}
                            onChange={(e) => setCalcStop(e.target.value)}
                            className="w-full bg-[#070a10] border border-white/[0.08] focus:border-cyan-500/50 rounded-xl px-2.5 py-1.5 text-xs font-mono text-white focus:outline-none"
                          />
                        </div>
                      </div>
                    </div>

                    {/* Sizing Outputs & Net Friction */}
                    {sizingResults && (
                      <div className="space-y-2 pt-2 border-t border-white/[0.06] text-xs font-mono tabular-nums">
                        <div className="p-2.5 rounded-xl bg-[#070a10] border border-cyan-500/30 space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="text-slate-400">Position Size:</span>
                            <span className="font-bold text-cyan-300 text-sm">{sizingResults.shares} Shares</span>
                          </div>
                          <div className="flex items-center justify-between text-[11px] text-slate-400">
                            <span>Margin Required:</span>
                            <span className="text-white font-semibold">{currSym}{sizingResults.marginRequired.toLocaleString()}</span>
                          </div>
                          <div className="flex items-center justify-between text-[11px] text-slate-400">
                            <span>Max Capital at Risk:</span>
                            <span className="text-rose-400 font-semibold">{currSym}{sizingResults.actualRiskAmount.toLocaleString()}</span>
                          </div>
                        </div>

                        {/* Regulatory Breakdown */}
                        <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] space-y-1 text-[11px]">
                          <div className="flex items-center justify-between text-slate-400 pb-1 border-b border-white/[0.04]">
                            <span>All-In Friction (STT+Brokerage+GST):</span>
                            <span className="font-bold text-amber-300">{currSym}{sizingResults.totalCharges}</span>
                          </div>
                          <div className="flex items-center justify-between text-slate-400">
                            <span>Required Breakeven Move:</span>
                            <span className="text-cyan-300 font-bold">+{currSym}{sizingResults.breakevenMovePts} ({sizingResults.breakevenMovePct}%)</span>
                          </div>
                          <div className="flex items-center justify-between text-slate-400">
                            <span>Net Profit @ Target 1 (1.5R):</span>
                            <span className="text-emerald-400 font-bold">+{currSym}{sizingResults.netT1.toLocaleString()}</span>
                          </div>
                          <div className="flex items-center justify-between text-slate-400">
                            <span>Net Profit @ Target 2 (2.5R):</span>
                            <span className="text-purple-300 font-bold">+{currSym}{sizingResults.netT2.toLocaleString()}</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Tab 6: MTF Matrix */}
                {sidebarTab === 'confluence' && (
                  <div className="pt-3 space-y-3">
                    <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs">
                      {data?.multi_timeframe?.screens?.map((s, idx) => (
                        <div key={idx} className="p-2.5 bg-[#070a10] border border-white/[0.08] rounded-xl">
                          <span className="text-[10px] text-slate-400 block font-sans uppercase font-bold mb-1">
                            {s.timeframe}
                          </span>
                          <span className={`inline-block text-[10px] font-bold px-2 py-0.5 rounded-full my-0.5 ${
                            s.trend === 'BULLISH' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
                          }`}>
                            {s.trend}
                          </span>
                          <span className="text-[10px] text-slate-400 block mt-0.5">RSI: {s.rsi}</span>
                        </div>
                      ))}
                    </div>

                    <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.08] flex items-center justify-between text-xs">
                      <span className="text-slate-400 font-medium">Consensus Bias:</span>
                      <span className="font-bold font-mono text-cyan-300 bg-cyan-500/10 px-2 py-0.5 rounded border border-cyan-500/30">
                        {data?.multi_timeframe?.confluence_bias || 'NEUTRAL'} ({data?.multi_timeframe?.confluence_score || 50}%)
                      </span>
                    </div>
                  </div>
                )}

                {/* Tab 7: Trade Log */}
                {sidebarTab === 'log' && (
                  <div className="pt-3 space-y-3">
                    <div className="flex items-center justify-between">
                      {(() => {
                        const closed = tradeLog.filter(t => t.status !== 'OPEN');
                        const totalPnl = closed.reduce((s, t) => s + (t.grossPnl || 0), 0);
                        const wins = closed.filter(t => t.status === 'WIN').length;
                        const winRate = closed.length ? Math.round((wins / closed.length) * 100) : 0;
                        return (
                          <div className="flex items-center gap-2 text-xs font-mono tabular-nums">
                            <span className="text-slate-400">{closed.length} cl · <strong className="text-white">{winRate}%</strong> W/R</span>
                            <span className={`px-2 py-0.5 rounded border font-bold ${totalPnl >= 0 ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border-rose-500/30'}`}>
                              {totalPnl >= 0 ? '+' : ''}{currSym}{totalPnl.toLocaleString()}
                            </span>
                          </div>
                        );
                      })()}
                      <div className="flex items-center gap-1.5">
                        {tradeLog.length > 0 && (
                          <button onClick={exportTradeLogCSV} className="p-1 rounded-lg bg-slate-800 text-slate-300 hover:text-white" title="Export CSV">
                            <Download className="w-3.5 h-3.5" />
                          </button>
                        )}
                        <button
                          onClick={() => setTradeLogOpen(!tradeLogOpen)}
                          className="px-2.5 py-1 rounded-lg bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 text-xs font-semibold"
                        >
                          {tradeLogOpen ? 'Close' : '+ Add'}
                        </button>
                      </div>
                    </div>

                    {/* Trade Entry Form */}
                    {tradeLogOpen && (
                      <div className="p-3 bg-[#070a10] rounded-xl border border-white/[0.08] space-y-2 text-xs">
                        <div className="flex items-center gap-2">
                          <button
                            onClick={() => setNewTrade({ ...newTrade, direction: 'LONG' })}
                            className={`flex-1 py-1 rounded-lg font-bold ${newTrade.direction === 'LONG' ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40' : 'bg-slate-900 text-slate-400'}`}
                          >
                            LONG
                          </button>
                          <button
                            onClick={() => setNewTrade({ ...newTrade, direction: 'SHORT' })}
                            className={`flex-1 py-1 rounded-lg font-bold ${newTrade.direction === 'SHORT' ? 'bg-rose-500/20 text-rose-400 border border-rose-500/40' : 'bg-slate-900 text-slate-400'}`}
                          >
                            SHORT
                          </button>
                        </div>
                        <div className="grid grid-cols-3 gap-2">
                          <input
                            type="number"
                            placeholder="Entry"
                            value={newTrade.entry}
                            onChange={(e) => setNewTrade({ ...newTrade, entry: e.target.value })}
                            className="bg-slate-950 border border-slate-800 rounded-lg p-1.5 text-white font-mono"
                          />
                          <input
                            type="number"
                            placeholder="Exit"
                            value={newTrade.exit}
                            onChange={(e) => setNewTrade({ ...newTrade, exit: e.target.value })}
                            className="bg-slate-950 border border-slate-800 rounded-lg p-1.5 text-white font-mono"
                          />
                          <input
                            type="number"
                            placeholder="Qty"
                            value={newTrade.qty}
                            onChange={(e) => setNewTrade({ ...newTrade, qty: e.target.value })}
                            className="bg-slate-950 border border-slate-800 rounded-lg p-1.5 text-white font-mono"
                          />
                        </div>
                        <button
                          onClick={addTradeEntry}
                          className="w-full py-1.5 bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 font-bold rounded-lg border border-cyan-500/40"
                        >
                          Record Execution
                        </button>
                      </div>
                    )}

                    {/* Trades List */}
                    <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1 scrollbar-thin">
                      {tradeLog.map(t => (
                        <div key={t.id} className="p-2 bg-[#070a10] border border-white/[0.06] rounded-xl flex items-center justify-between text-xs font-mono">
                          <div>
                            <span className="font-bold text-white mr-1.5">{t.ticker}</span>
                            <span className={`text-[10px] font-bold ${t.direction === 'LONG' ? 'text-emerald-400' : 'text-rose-400'}`}>
                              {t.direction}
                            </span>
                            <span className="text-[10px] text-slate-500 block">
                              {currSym}{t.entry} → {t.exit ? `${currSym}${t.exit}` : 'OPEN'} ({t.qty} sh)
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            {t.grossPnl !== null ? (
                              <span className={`font-bold ${t.grossPnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                                {t.grossPnl >= 0 ? '+' : ''}{currSym}{t.grossPnl}
                              </span>
                            ) : (
                              <span className="text-amber-400 font-bold">OPEN</span>
                            )}
                            <button onClick={() => removeTrade(t.id)} className="text-slate-600 hover:text-rose-400">
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* ── LOWER INTELLIGENCE GRID: RADAR SCANNER & DEALS SCANNER ── */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Intraday Radar Scanner */}
            <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-4 sm:p-5 backdrop-blur-md shadow-xl flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-center justify-between pb-3 border-b border-white/[0.06]">
                  <div className="flex items-center gap-2.5">
                    <div className="p-2 rounded-xl bg-amber-500/15 border border-amber-500/30 text-amber-400 shadow-sm">
                      <Zap className="w-4 h-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-white tracking-wide">
                        Intraday Radar Scanner ({scannerMarket})
                      </h3>
                      <p className="text-[11px] text-slate-400">Real-time breakouts &amp; volume anomalies</p>
                    </div>
                  </div>
                  <InfoBadge infoKey="intraday_rvol" />
                </div>

                {/* Filter Tabs */}
                <div className="flex items-center gap-1.5 mt-2 overflow-x-auto pb-1 scrollbar-none text-[11px] font-mono">
                  {['ALL', 'ORB', 'RVOL', 'GAINERS', 'LOSERS'].map(f => (
                    <button
                      key={f}
                      onClick={() => setScannerFilter(f)}
                      className={`px-2 py-0.5 rounded-lg font-bold transition ${
                        scannerFilter === f
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 shadow-sm'
                          : 'bg-[#070a10] text-slate-400 border border-white/[0.04] hover:text-white'
                      }`}
                    >
                      {f}
                    </button>
                  ))}
                </div>

                <div className="mt-3 space-y-1.5 max-h-60 overflow-y-auto pr-1 scrollbar-thin">
                  {scannerLoading ? (
                    <div className="h-36 flex items-center justify-center text-xs text-slate-400 gap-2">
                      <RefreshCw className="w-4 h-4 animate-spin text-cyan-400" />
                      <span>Scanning high-liquidity stocks...</span>
                    </div>
                  ) : filteredScannerData.length > 0 ? (
                    filteredScannerData.map(item => (
                      <div
                        key={item.ticker}
                        onClick={() => changeTicker(item.ticker)}
                        className={`flex items-center justify-between p-2.5 rounded-xl border transition cursor-pointer ${
                          ticker === item.ticker
                            ? 'bg-cyan-500/15 border-cyan-500/50 shadow-sm'
                            : 'bg-[#070a10] border-white/[0.06] hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center gap-2.5">
                          <span className="font-bold text-xs text-white">{item.ticker.split('.')[0]}</span>
                          <span className={`text-[9px] font-bold px-1.5 py-0.2 rounded border ${
                            item.orb_status === 'BREAKOUT' ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' :
                            item.orb_status === 'BREAKDOWN' ? 'bg-rose-500/20 text-rose-300 border-rose-500/40' :
                            'bg-slate-800 text-slate-400 border-slate-700'
                          }`}>
                            {item.orb_status}
                          </span>
                          {item.rvol && (
                            <span className="text-[9px] text-amber-300 font-mono">
                              RVOL {item.rvol}×
                            </span>
                          )}
                        </div>

                        <div className="text-right font-mono text-xs tabular-nums">
                          <span className="text-white font-bold">{item.currency_symbol}{item.price}</span>
                          <span className={`ml-2 font-bold ${item.change_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                            {item.change_pct >= 0 ? '+' : ''}{item.change_pct}%
                          </span>
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="h-32 flex items-center justify-center text-xs text-slate-500">
                      No matching opportunities in current filter
                    </div>
                  )}
                </div>
              </div>

              <div className="pt-2 border-t border-white/[0.06] flex items-center justify-between text-xs text-slate-400">
                <span>Click opportunity to load into terminal</span>
                <button onClick={fetchScanner} className="text-cyan-400 hover:text-cyan-300 font-semibold flex items-center gap-1">
                  <RefreshCw className="w-3 h-3" /> Rescan
                </button>
              </div>
            </div>

            {/* NSE Block & Bulk Deals Scanner */}
            <div className="bg-[#0b0f17]/90 border border-white/[0.08] rounded-2xl p-4 sm:p-5 backdrop-blur-md shadow-xl flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-center justify-between pb-3 border-b border-white/[0.06]">
                  <div className="flex items-center gap-2.5">
                    <div className="p-2 rounded-xl bg-purple-500/15 border border-purple-500/30 text-purple-400 shadow-sm">
                      <Layers className="w-4 h-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-white tracking-wide">
                        NSE Institutional Block &amp; Bulk Deals
                      </h3>
                      <p className="text-[11px] text-slate-400">Large fund movements &amp; block transitions</p>
                    </div>
                  </div>
                  <InfoBadge infoKey="block_bulk_deals" />
                </div>

                <div className="mt-3 space-y-1.5 max-h-60 overflow-y-auto pr-1 scrollbar-thin">
                  {blockDealsLoading ? (
                    <div className="h-36 flex items-center justify-center text-xs text-slate-400 gap-2">
                      <RefreshCw className="w-4 h-4 animate-spin text-purple-400" />
                      <span>Tracking institutional transaction blotter...</span>
                    </div>
                  ) : blockDeals ? (
                    [
                      ...(blockDeals.large_deals || []),
                      ...(blockDeals.block_deals || []),
                      ...(blockDeals.bulk_deals || [])
                    ].slice(0, 10).map((deal, idx) => (
                      <div
                        key={idx}
                        onClick={() => {
                          const sym = deal.symbol ? `${deal.symbol}.NS` : null;
                          if (sym) changeTicker(sym);
                        }}
                        className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] hover:border-purple-500/40 transition cursor-pointer flex items-center justify-between text-xs"
                      >
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-white font-mono">{deal.symbol || deal.ticker}</span>
                            <span className={`text-[9px] font-bold px-1.5 py-0.2 rounded border uppercase font-mono ${
                              deal.trade_type === 'BUY' ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border-rose-500/30'
                            }`}>
                              {deal.trade_type || 'DEAL'}
                            </span>
                            <span className="text-[10px] text-slate-500 truncate max-w-[140px]">{deal.client || deal.client_name}</span>
                          </div>
                        </div>

                        <div className="text-right font-mono tabular-nums">
                          <span className="text-white font-bold block">₹{deal.price ?? deal.avg_price ?? '—'}</span>
                          <span className="text-[10px] text-slate-400">
                            {deal.quantity ? `${(deal.quantity / 100000).toFixed(2)}L sh` : 'Block'}
                          </span>
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="h-36 flex items-center justify-center text-xs text-slate-500">
                      No block deals reported in current session.
                    </div>
                  )}
                </div>
              </div>

              <div className="pt-2 border-t border-white/[0.06] flex items-center justify-between text-xs text-slate-400">
                <span>Click deal symbol to load into terminal</span>
                <div className="flex items-center gap-2">
                  <button onClick={exportBlockDealsCSV} className="text-slate-400 hover:text-white flex items-center gap-1 font-semibold">
                    <Download className="w-3 h-3" /> Export CSV
                  </button>
                  <button onClick={fetchBlockDeals} className="text-purple-400 hover:text-purple-300 font-semibold flex items-center gap-1">
                    <RefreshCw className="w-3 h-3" /> Refresh Blotter
                  </button>
                </div>
              </div>
            </div>
          </div>

          {/* ── PRO HOTKEYS HUD MODAL ── */}
          {showHotkeysModal && (
            <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
              <div className="bg-[#0b0f17] border border-cyan-500/40 rounded-2xl max-w-lg w-full p-5 space-y-4 shadow-2xl relative">
                <div className="flex items-center justify-between pb-3 border-b border-white/[0.08]">
                  <div className="flex items-center gap-2">
                    <Keyboard className="w-5 h-5 text-cyan-400" />
                    <h3 className="font-bold text-white text-base">Pro Terminal Hotkeys</h3>
                  </div>
                  <button onClick={() => setShowHotkeysModal(false)} className="text-slate-400 hover:text-white">
                    <X className="w-5 h-5" />
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Command Search</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">⌘K</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Pause / Resume Stream</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">Space</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Cycle Timeframes</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">T</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Toggle Bracket on Chart</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">P</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Copy Battle Plan</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">C</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Jump to Sizing Calc</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">B</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Trader&apos;s Scratchpad</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">J</kbd>
                  </div>
                  <div className="p-2.5 rounded-xl bg-[#070a10] border border-white/[0.06] flex items-center justify-between">
                    <span className="text-slate-400 font-sans">Sub-Charts (Vol/RSI/CVD..)</span>
                    <kbd className="px-2 py-0.5 rounded bg-slate-800 text-cyan-300 border border-slate-700 font-bold">1 - 6</kbd>
                  </div>
                </div>

                <div className="pt-2 text-[11px] text-slate-400 text-center font-sans">
                  Press <kbd className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">Esc</kbd> anytime to dismiss overlays and modals
                </div>
              </div>
            </div>
          )}

        </main>
      </div>
    </div>
  );
}
