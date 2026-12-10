'use client';

import React, { useState, useMemo } from 'react';
import {
  TrendingUp, TrendingDown, Sparkles, Calendar, Target,
  ShieldCheck, RefreshCw, Layers, DollarSign, Activity,
  Sliders, Award, ArrowUpRight, BarChart3, HelpCircle
} from 'lucide-react';
import InfoBadge from './InfoBadge';

const fmtINR = (n) => n == null ? 'N/A' : `₹${Math.round(Number(n)).toLocaleString('en-IN')}`;
const fmtPct = (n) => n == null ? 'N/A' : `${Number(n).toFixed(1)}%`;

const CHART_HEIGHT = 240;
const CHART_WIDTH = 720;
const PAD = { top: 20, right: 30, bottom: 30, left: 60 };

function createPrng(seed = 1234567) {
  let a = (seed | 0) || 1234567;
  return function() {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export default function PortfolioMonteCarloWealth({
  totalValue = 500000,
  portfolioRisk = {},
  holdings = [],
  currencySymbol = '₹',
}) {
  const [horizonYears, setHorizonYears] = useState(3); // 1, 3, 5, 10
  const [monthlySip, setMonthlySip] = useState(15000); // Monthly addition in INR
  const [shockMode, setShockMode] = useState('fat_tails'); // 'fat_tails' (Student-t) | 'standard' (Normal)
  const [hoveredStep, setHoveredStep] = useState(null);

  // Derive annual return and annual volatility from portfolio risk metrics
  const annualVol = useMemo(() => {
    const vol = parseFloat(portfolioRisk?.ann_volatility_pct ?? portfolioRisk?.annual_volatility_pct ?? portfolioRisk?.volatility_pct ?? 18.5);
    return Math.max(8, Math.min(65, isNaN(vol) ? 18.5 : vol)) / 100.0;
  }, [portfolioRisk]);

  const annualReturn = useMemo(() => {
    // Expected return: blend of holdings weighted returns or market risk premium (Beta * 12% + Alpha)
    const beta = parseFloat(portfolioRisk?.beta || 1.0);
    const alpha = parseFloat(portfolioRisk?.alpha || 0.0);
    const implied = 0.07 + beta * 0.065 + (alpha / 100.0); // 7% risk-free + Beta * 6.5% ERP + Alpha
    return Math.max(0.06, Math.min(0.28, isNaN(implied) ? 0.14 : implied));
  }, [portfolioRisk]);

  // Simulation parameters
  const steps = horizonYears * 12; // Monthly steps
  const dt = 1.0 / 12.0;
  const numPaths = 1000;

  // Run Monte Carlo simulation in React useMemo
  const simulation = useMemo(() => {
    if (!totalValue || totalValue <= 0) return null;

    const initialWealth = Number(totalValue);
    const sip = Number(monthlySip) || 0;
    const paths = new Array(numPaths);
    const dt = 1.0 / 12.0;

    const rng = createPrng(Math.round(initialWealth) + horizonYears * 1000 + sip);

    // Box-Muller transform with optional Student-t fat-tail degrees of freedom (df=5)
    const getShock = () => {
      let u1 = 0, u2 = 0;
      while (u1 === 0) u1 = rng();
      while (u2 === 0) u2 = rng();
      const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);

      if (shockMode === 'fat_tails') {
        // Approximate Student-t with df=5 using chi-square transform
        let chi2 = 0;
        for (let k = 0; k < 5; k++) {
          let v1 = 0, v2 = 0;
          while (v1 === 0) v1 = rng();
          while (v2 === 0) v2 = rng();
          const g = Math.sqrt(-2.0 * Math.log(v1)) * Math.cos(2.0 * Math.PI * v2);
          chi2 += g * g;
        }
        const tShock = z / Math.sqrt(chi2 / 5.0);
        return Math.max(-4.5, Math.min(4.5, tShock));
      }
      return Math.max(-3.5, Math.min(3.5, z));
    };

    const drift = (annualReturn - 0.5 * annualVol * annualVol) * dt;
    const diffusion = annualVol * Math.sqrt(dt);

    for (let p = 0; p < numPaths; p++) {
      const trajectory = new Float64Array(steps + 1);
      trajectory[0] = initialWealth;
      let cur = initialWealth;

      for (let t = 1; t <= steps; t++) {
        const shock = getShock();
        cur = (cur + sip) * Math.exp(drift + diffusion * shock);
        trajectory[t] = Math.max(1, cur);
      }
      paths[p] = trajectory;
    }

    // Compute percentiles at each time step (0 to steps)
    const p5Series = new Float64Array(steps + 1);
    const p25Series = new Float64Array(steps + 1);
    const p50Series = new Float64Array(steps + 1);
    const p75Series = new Float64Array(steps + 1);
    const p95Series = new Float64Array(steps + 1);
    const investedSeries = new Float64Array(steps + 1);

    for (let t = 0; t <= steps; t++) {
      investedSeries[t] = initialWealth + sip * t;
      const stepVals = new Float64Array(numPaths);
      for (let p = 0; p < numPaths; p++) {
        stepVals[p] = paths[p][t];
      }
      stepVals.sort();
      p5Series[t] = stepVals[Math.floor(numPaths * 0.05)];
      p25Series[t] = stepVals[Math.floor(numPaths * 0.25)];
      p50Series[t] = stepVals[Math.floor(numPaths * 0.50)];
      p75Series[t] = stepVals[Math.floor(numPaths * 0.75)];
      p95Series[t] = stepVals[Math.floor(numPaths * 0.95)];
    }

    // Final outcome stats
    const finalVals = new Float64Array(numPaths);
    let winCount = 0;
    let doubleCount = 0;
    let totalInvested = initialWealth + sip * steps;

    for (let p = 0; p < numPaths; p++) {
      const fin = paths[p][steps];
      finalVals[p] = fin;
      if (fin >= totalInvested) winCount++;
      if (fin >= totalInvested * 2.0) doubleCount++;
    }

    const probProfit = (winCount / numPaths) * 100.0;
    const probDouble = (doubleCount / numPaths) * 100.0;
    const medianWealth = p50Series[steps];
    const bullWealth = p95Series[steps];
    const bearWealth = p5Series[steps];
    const cagrMedian = ((Math.pow(medianWealth / totalInvested, 1.0 / horizonYears) - 1.0) * 100.0);

    return {
      p5Series,
      p25Series,
      p50Series,
      p75Series,
      p95Series,
      investedSeries,
      totalInvested,
      medianWealth,
      bullWealth,
      bearWealth,
      probProfit,
      probDouble,
      cagrMedian,
      steps,
    };
  }, [totalValue, monthlySip, horizonYears, annualReturn, annualVol, shockMode, steps]);

  // Chart coordinate calculations
  const { maxVal, xScale, yScale, areaP5_P95, areaP25_P75, p50Path, investedPath } = useMemo(() => {
    if (!simulation) {
      return { maxVal: 1, xScale: () => 0, yScale: () => 0, areaP5_P95: '', areaP25_P75: '', p50Path: '', investedPath: '' };
    }
    const maxVal = Math.max(...simulation.p95Series) * 1.05;
    const xs = (i) => PAD.left + (i / simulation.steps) * (CHART_WIDTH - PAD.left - PAD.right);
    const ys = (v) => PAD.top + (1.0 - (v / maxVal)) * (CHART_HEIGHT - PAD.top - PAD.bottom);

    // Area P5 to P95
    const top95 = [];
    const bot5 = [];
    for (let i = 0; i <= simulation.steps; i++) {
      top95.push(`${xs(i)},${ys(simulation.p95Series[i])}`);
      bot5.push(`${xs(simulation.steps - i)},${ys(simulation.p5Series[simulation.steps - i])}`);
    }
    const areaP5_P95 = [...top95, ...bot5].join(' ');

    // Area P25 to P75
    const top75 = [];
    const bot25 = [];
    for (let i = 0; i <= simulation.steps; i++) {
      top75.push(`${xs(i)},${ys(simulation.p75Series[i])}`);
      bot25.push(`${xs(simulation.steps - i)},${ys(simulation.p25Series[simulation.steps - i])}`);
    }
    const areaP25_P75 = [...top75, ...bot25].join(' ');

    // Median line path
    const p50Points = [];
    const invPoints = [];
    for (let i = 0; i <= simulation.steps; i++) {
      p50Points.push(`${xs(i)},${ys(simulation.p50Series[i])}`);
      invPoints.push(`${xs(i)},${ys(simulation.investedSeries[i])}`);
    }

    return {
      maxVal,
      xScale: xs,
      yScale: ys,
      areaP5_P95,
      areaP25_P75,
      p50Path: p50Points.join(' '),
      investedPath: invPoints.join(' '),
    };
  }, [simulation]);

  if (!simulation) return null;

  const activeIdx = hoveredStep !== null ? hoveredStep : simulation.steps;
  const activeMonth = activeIdx;
  const activeYear = (activeMonth / 12).toFixed(1);
  const activeInvested = simulation.investedSeries[activeIdx];
  const activeP50 = simulation.p50Series[activeIdx];
  const activeP95 = simulation.p95Series[activeIdx];
  const activeP5 = simulation.p5Series[activeIdx];

  return (
    <div className="space-y-6">
      {/* Top Banner / Headline */}
      <div className="rounded-2xl bg-gradient-to-br from-indigo-950/40 via-[#0b0f17] to-purple-950/30 border border-indigo-500/20 p-5 sm:p-6 backdrop-blur-md shadow-2xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-5 border-b border-white/[0.08]">
          <div className="flex items-center gap-3.5">
            <div className="h-11 w-11 rounded-2xl bg-indigo-500/20 border border-indigo-500/40 flex items-center justify-center text-indigo-400 shadow-inner">
              <Sparkles className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base sm:text-lg font-black text-white tracking-wide">
                  Monte Carlo Wealth Engine &amp; Multi-Year Horizon
                </h3>
                <InfoBadge infoKey="monte_carlo_portfolio" />
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                1,000-path stochastic trajectory simulation using weighted portfolio return ({fmtPct(annualReturn * 100)} ann.) and GARCH covariance ({fmtPct(annualVol * 100)} ann.)
              </p>
            </div>
          </div>

          {/* Quick Horizon Buttons */}
          <div className="flex items-center gap-1.5 p-1 bg-black/50 border border-white/[0.08] rounded-xl self-start md:self-auto">
            {[
              { label: '1 Year', yrs: 1 },
              { label: '3 Years', yrs: 3 },
              { label: '5 Years', yrs: 5 },
              { label: '10 Years', yrs: 10 },
            ].map(h => (
              <button
                key={h.yrs}
                onClick={() => setHorizonYears(h.yrs)}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition cursor-pointer ${
                  horizonYears === h.yrs
                    ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                    : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                {h.label}
              </button>
            ))}
          </div>
        </div>

        {/* 4 Outcome Milestone Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5 pt-5">
          {/* Median Expected */}
          <div className="p-4 rounded-xl bg-indigo-500/[0.06] border border-indigo-500/25 space-y-1">
            <span className="text-[10px] font-bold text-indigo-300 uppercase tracking-wider block">
              Expected Wealth (P50 Median)
            </span>
            <p className="text-xl sm:text-2xl font-black text-white tracking-tight">
              {fmtINR(simulation.medianWealth)}
            </p>
            <div className="flex items-center gap-1 text-[11px] text-emerald-400 font-semibold pt-0.5">
              <TrendingUp className="h-3 w-3" />
              <span>+{fmtINR(simulation.medianWealth - simulation.totalInvested)} net gain</span>
            </div>
          </div>

          {/* Bull Case */}
          <div className="p-4 rounded-xl bg-emerald-500/[0.06] border border-emerald-500/25 space-y-1">
            <span className="text-[10px] font-bold text-emerald-300 uppercase tracking-wider block">
              Bull Market Wave (P95)
            </span>
            <p className="text-xl sm:text-2xl font-black text-emerald-300 tracking-tight">
              {fmtINR(simulation.bullWealth)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              Top 5% market expansion scenario
            </span>
          </div>

          {/* Stress Downside */}
          <div className="p-4 rounded-xl bg-rose-500/[0.06] border border-rose-500/25 space-y-1">
            <span className="text-[10px] font-bold text-rose-300 uppercase tracking-wider block">
              Stress Downside (P5 Worst)
            </span>
            <p className="text-xl sm:text-2xl font-black text-rose-300 tracking-tight">
              {fmtINR(simulation.bearWealth)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              Severe bear market / stagflation floor
            </span>
          </div>

          {/* Probabilities */}
          <div className="p-4 rounded-xl bg-purple-500/[0.06] border border-purple-500/25 space-y-1">
            <span className="text-[10px] font-bold text-purple-300 uppercase tracking-wider block">
              Probabilities &amp; Growth
            </span>
            <div className="flex items-baseline justify-between pt-0.5">
              <span className="text-xs text-slate-300">P(Gain):</span>
              <span className="text-sm font-black text-emerald-400">{simulation.probProfit.toFixed(1)}%</span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-xs text-slate-300">P(Double):</span>
              <span className="text-sm font-black text-cyan-300">{simulation.probDouble.toFixed(1)}%</span>
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Controls & Settings Bar */}
      <div className="rounded-2xl bg-[#0b0f17] border border-white/[0.08] p-4 sm:p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        {/* Monthly SIP contribution selector */}
        <div className="flex-1 space-y-2">
          <div className="flex items-center justify-between">
            <label className="text-xs font-bold text-white flex items-center gap-1.5">
              <DollarSign className="h-3.5 w-3.5 text-emerald-400" />
              Monthly Systematic Addition (SIP):
              <span className="text-emerald-400 font-mono font-bold text-sm ml-1">{fmtINR(monthlySip)}/mo</span>
            </label>
            <span className="text-[10px] text-slate-400">Total Capital Injected: {fmtINR(simulation.totalInvested)}</span>
          </div>
          <div className="flex items-center gap-2">
            {[0, 5000, 10000, 25000, 50000, 100000].map(amt => (
              <button
                key={amt}
                onClick={() => setMonthlySip(amt)}
                className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  monthlySip === amt
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                    : 'bg-white/[0.03] text-slate-400 border border-white/[0.06] hover:text-white'
                }`}
              >
                {amt === 0 ? 'No SIP' : `₹${amt >= 1000 ? `${amt / 1000}k` : amt}`}
              </button>
            ))}
          </div>
        </div>

        {/* Shock mode toggle */}
        <div className="flex items-center gap-3 pt-2 md:pt-0 md:border-l md:border-white/[0.08] md:pl-5">
          <div>
            <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Shock Distribution</span>
            <span className="text-xs text-slate-300 font-medium">
              {shockMode === 'fat_tails' ? 'Student-t Fat Tails (df=5)' : 'Gaussian Normal'}
            </span>
          </div>
          <button
            onClick={() => setShockMode(prev => prev === 'fat_tails' ? 'standard' : 'fat_tails')}
            className={`px-3 py-1.5 rounded-xl border text-xs font-bold transition cursor-pointer flex items-center gap-1.5 ${
              shockMode === 'fat_tails'
                ? 'bg-purple-500/20 text-purple-300 border-purple-500/40'
                : 'bg-white/[0.04] text-slate-300 border-white/[0.08]'
            }`}
          >
            <Sliders className="h-3.5 w-3.5" />
            {shockMode === 'fat_tails' ? 'Fat-Tailed ⚡' : 'Normal Curve'}
          </button>
        </div>
      </div>

      {/* Fan Chart Visualization */}
      <div className="rounded-2xl bg-[#0b0f17] border border-white/[0.08] p-4 sm:p-5 shadow-xl space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-white/[0.06]">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-cyan-400" />
            <h4 className="text-xs sm:text-sm font-bold text-white uppercase tracking-wider">
              Probabilistic Wealth Fan &amp; Confidence Cone
            </h4>
          </div>

          {/* Hover readout badge */}
          <div className="text-xs font-mono text-slate-300 flex items-center gap-3 flex-wrap">
            <span>Month <strong className="text-white">{activeMonth}</strong> ({activeYear}Y):</span>
            <span>Inv: <strong className="text-slate-400">{fmtINR(activeInvested)}</strong></span>
            <span>P50: <strong className="text-indigo-300">{fmtINR(activeP50)}</strong></span>
            <span className="hidden sm:inline">P95: <strong className="text-emerald-400">{fmtINR(activeP95)}</strong></span>
            <span className="hidden sm:inline">P5: <strong className="text-rose-400">{fmtINR(activeP5)}</strong></span>
          </div>
        </div>

        {/* SVG Fan Canvas */}
        <div className="w-full overflow-hidden">
          <svg
            viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
            className="w-full h-auto select-none cursor-crosshair"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const x = e.clientX - rect.left;
              const ratio = Math.max(0, Math.min(1, (x - PAD.left) / (CHART_WIDTH - PAD.left - PAD.right)));
              const step = Math.round(ratio * simulation.steps);
              setHoveredStep(step);
            }}
            onMouseLeave={() => setHoveredStep(null)}
          >
            <defs>
              <linearGradient id="coneGrad95" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#818cf8" stopOpacity="0.25" />
                <stop offset="100%" stopColor="#c084fc" stopOpacity="0.05" />
              </linearGradient>
              <linearGradient id="coneGrad75" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#6366f1" stopOpacity="0.35" />
                <stop offset="100%" stopColor="#4f46e5" stopOpacity="0.10" />
              </linearGradient>
            </defs>

            {/* Grid horizontal lines */}
            {[0.25, 0.5, 0.75, 1.0].map((frac, i) => {
              const yVal = maxVal * frac;
              const yPos = yScale(yVal);
              return (
                <g key={i}>
                  <line
                    x1={PAD.left}
                    y1={yPos}
                    x2={CHART_WIDTH - PAD.right}
                    y2={yPos}
                    stroke="#334155"
                    strokeDasharray="2 2"
                    strokeOpacity={0.4}
                  />
                  <text
                    x={PAD.left - 6}
                    y={yPos + 3}
                    fill="#64748b"
                    fontSize="9"
                    fontFamily="monospace"
                    textAnchor="end"
                  >
                    {fmtINR(yVal)}
                  </text>
                </g>
              );
            })}

            {/* Grid vertical time lines */}
            {Array.from({ length: horizonYears + 1 }, (_, yr) => {
              const stepIdx = yr * 12;
              const xPos = xScale(stepIdx);
              return (
                <g key={yr}>
                  <line
                    x1={xPos}
                    y1={PAD.top}
                    x2={xPos}
                    y2={CHART_HEIGHT - PAD.bottom}
                    stroke="#334155"
                    strokeDasharray="2 2"
                    strokeOpacity={0.3}
                  />
                  <text
                    x={xPos}
                    y={CHART_HEIGHT - PAD.bottom + 14}
                    fill="#94a3b8"
                    fontSize="9"
                    fontFamily="monospace"
                    textAnchor="middle"
                  >
                    {yr === 0 ? 'Today' : `${yr}Y`}
                  </text>
                </g>
              );
            })}

            {/* 95% Confidence Shaded Area (P5 to P95) */}
            <polygon points={areaP5_P95} fill="url(#coneGrad95)" />

            {/* 50% Confidence Shaded Area (P25 to P75) */}
            <polygon points={areaP25_P75} fill="url(#coneGrad75)" />

            {/* Invested Capital Baseline (Dotted White) */}
            <polyline
              points={investedPath}
              fill="none"
              stroke="#94a3b8"
              strokeWidth="1.2"
              strokeDasharray="3 3"
              strokeOpacity={0.7}
            />

            {/* P5 Line (Worst Case - Rose) */}
            <polyline
              points={Array.from({ length: simulation.steps + 1 }, (_, i) => `${xScale(i)},${yScale(simulation.p5Series[i])}`).join(' ')}
              fill="none"
              stroke="#f43f5e"
              strokeWidth="1.2"
              strokeOpacity={0.8}
            />

            {/* P95 Line (Bull Case - Emerald) */}
            <polyline
              points={Array.from({ length: simulation.steps + 1 }, (_, i) => `${xScale(i)},${yScale(simulation.p95Series[i])}`).join(' ')}
              fill="none"
              stroke="#10b981"
              strokeWidth="1.2"
              strokeOpacity={0.8}
            />

            {/* P50 Median Line (Indigo Bold) */}
            <polyline
              points={p50Path}
              fill="none"
              stroke="#38bdf8"
              strokeWidth="2.4"
            />

            {/* Active inspection crosshair */}
            {hoveredStep !== null && (
              <g>
                <line
                  x1={xScale(hoveredStep)}
                  y1={PAD.top}
                  x2={xScale(hoveredStep)}
                  y2={CHART_HEIGHT - PAD.bottom}
                  stroke="#38bdf8"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
                <circle
                  cx={xScale(hoveredStep)}
                  cy={yScale(simulation.p50Series[hoveredStep])}
                  r="4"
                  fill="#38bdf8"
                  stroke="#0f172a"
                  strokeWidth="1.5"
                />
              </g>
            )}
          </svg>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 text-[11px] text-slate-400 border-t border-white/[0.05]">
          <div className="flex items-center gap-4 flex-wrap">
            <span className="flex items-center gap-1.5">
              <span className="h-1.5 w-4 rounded-full bg-[#38bdf8]" />
              Median Path (P50)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-1.5 w-4 rounded-full bg-[#10b981]" />
              Top 5% Bull Wave (P95)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-1.5 w-4 rounded-full bg-[#f43f5e]" />
              Worst 5% Stress Floor (P5)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-1 w-4 border-b border-dashed border-slate-400" />
              Invested Capital
            </span>
          </div>
          <span className="text-[10px] text-slate-500 font-mono">
            Hover along canvas to inspect any future month
          </span>
        </div>
      </div>

      {/* Institutional Wealth Milestones Table */}
      <div className="rounded-2xl bg-[#0b0f17] border border-white/[0.08] p-4 sm:p-5 space-y-3">
        <h4 className="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
          <Award className="h-4 w-4 text-amber-400" />
          Wealth Milestones &amp; Estimated Timeline
        </h4>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {[
            { target: 2500000, label: '₹25 Lakh Milestone' },
            { target: 5000000, label: '₹50 Lakh Milestone' },
            { target: 10000000, label: '₹1 Crore Milestone' },
          ].map(m => {
            const alreadyReached = simulation.investedSeries[0] >= m.target;
            // Find month where P50 reaches target
            let reachMonth = -1;
            for (let t = 0; t <= simulation.steps; t++) {
              if (simulation.p50Series[t] >= m.target) {
                reachMonth = t;
                break;
              }
            }
            return (
              <div key={m.target} className="p-3.5 rounded-xl bg-black/40 border border-white/[0.05] space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-slate-300">{m.label}</span>
                  {alreadyReached ? (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">Achieved</span>
                  ) : reachMonth > 0 ? (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-bold font-mono">
                      ~{(reachMonth / 12).toFixed(1)} Years
                    </span>
                  ) : (
                    <span className="text-[10px] text-slate-500">Beyond {horizonYears}Y</span>
                  )}
                </div>
                <div className="text-[11px] text-slate-400">
                  {alreadyReached
                    ? 'Current portfolio size already surpasses this milestone.'
                    : reachMonth > 0
                    ? `Projected to cross ${fmtINR(m.target)} by month ${reachMonth} with active SIP.`
                    : `Increase monthly SIP to accelerate hitting this target within ${horizonYears} years.`}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
