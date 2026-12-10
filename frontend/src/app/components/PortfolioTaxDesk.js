'use client';

import React, { useState, useMemo } from 'react';
import {
  ShieldAlert, ShieldCheck, DollarSign, TrendingUp, TrendingDown,
  Clock, Calendar, Layers, Zap, Scale, Award, ArrowRight,
  HelpCircle, CheckCircle2, AlertCircle, Copy, Check
} from 'lucide-react';
import InfoBadge from './InfoBadge';

const fmtINR = (n) => n == null ? 'N/A' : `₹${Math.round(Number(n)).toLocaleString('en-IN')}`;
const fmtPct = (n) => n == null ? 'N/A' : `${Number(n).toFixed(2)}%`;

export default function PortfolioTaxDesk({
  holdings = [],
  totalValue = 0,
  totalCost = 0,
  currencySymbol = '₹',
}) {
  // Holding tenure map: true = Long Term (>= 1 Year), false = Short Term (< 1 Year)
  // Default: assume long term for positions in profit >= 15%, short term for others, but let user toggle
  const [tenureMap, setTenureMap] = useState(() => {
    const init = {};
    holdings.forEach((h, idx) => {
      init[h.ticker] = idx % 2 === 0;
    });
    return init;
  });

  // Preserve user overrides while initializing any newly added tickers
  const syncedTenureMap = useMemo(() => {
    const next = { ...tenureMap };
    holdings.forEach((h, idx) => {
      if (next[h.ticker] === undefined) {
        next[h.ticker] = idx % 2 === 0;
      }
    });
    return next;
  }, [holdings, tenureMap]);

  const [copiedPlan, setCopiedPlan] = useState(false);

  const toggleTenure = (ticker) => {
    setTenureMap(prev => ({
      ...prev,
      [ticker]: !prev[ticker],
    }));
  };

  const setAllTenure = (isLongTerm) => {
    const next = {};
    holdings.forEach(h => {
      next[h.ticker] = isLongTerm;
    });
    setTenureMap(next);
  };

  // Indian Budget 2024 Tax Parameters
  const STCG_RATE = 0.20; // 20% Section 111A
  const LTCG_RATE = 0.125; // 12.5% Section 112A
  const LTCG_EXEMPTION = 125000; // ₹1.25 Lakh annual exemption

  const taxAnalysis = useMemo(() => {
    const classifiedHoldings = holdings.map(h => {
      const cost = h.cost_basis ?? h.cost ?? 0;
      const pnl = h.unrealized_pnl ?? h.pnl ?? ((h.curr_value ?? 0) - cost);
      const isLTCG = syncedTenureMap[h.ticker] ?? true;
      return {
        ...h,
        cost_basis: cost,
        pnl,
        isLTCG,
      };
    });

    const ltcgGains = classifiedHoldings.filter(h => h.isLTCG && h.pnl > 0).reduce((acc, h) => acc + h.pnl, 0);
    const ltcgLosses = classifiedHoldings.filter(h => h.isLTCG && h.pnl < 0).reduce((acc, h) => acc + Math.abs(h.pnl), 0);
    const stcgGains = classifiedHoldings.filter(h => !h.isLTCG && h.pnl > 0).reduce((acc, h) => acc + h.pnl, 0);
    const stcgLosses = classifiedHoldings.filter(h => !h.isLTCG && h.pnl < 0).reduce((acc, h) => acc + Math.abs(h.pnl), 0);

    // Net STCG (can set off STCG losses)
    const netStcgProfit = Math.max(0, stcgGains - stcgLosses);
    const stcgTax = netStcgProfit * STCG_RATE;

    // Net LTCG (losses offset LTCG gains)
    const netLtcgProfit = Math.max(0, ltcgGains - ltcgLosses);
    const taxableLtcg = Math.max(0, netLtcgProfit - LTCG_EXEMPTION);
    const ltcgTax = taxableLtcg * LTCG_RATE;
    const exemptionUsed = Math.min(netLtcgProfit, LTCG_EXEMPTION);
    const exemptionRemaining = Math.max(0, LTCG_EXEMPTION - exemptionUsed);

    const totalTaxLiability = stcgTax + ltcgTax;
    const totalGrossGains = stcgGains + ltcgGains;
    const totalLosses = stcgLosses + ltcgLosses;
    const netGain = totalGrossGains - totalLosses;
    const netTakeHome = totalValue - totalTaxLiability;
    const effectiveTaxRate = netGain > 0 ? (totalTaxLiability / netGain) * 100 : 0;

    // Tax-loss harvesting opportunities: underwater stocks
    const harvestingCandidates = classifiedHoldings.filter(h => h.pnl < 0);
    const potentialTaxSavings = harvestingCandidates.reduce((acc, h) => {
      // Selling short-term loss saves 20%; selling long-term saves 12.5%
      const rate = h.isLTCG ? LTCG_RATE : STCG_RATE;
      return acc + Math.abs(h.pnl) * rate;
    }, 0);

    return {
      classifiedHoldings,
      stcgGains,
      stcgLosses,
      netStcgProfit,
      stcgTax,
      ltcgGains,
      ltcgLosses,
      netLtcgProfit,
      taxableLtcg,
      ltcgTax,
      exemptionUsed,
      exemptionRemaining,
      totalTaxLiability,
      netGain,
      netTakeHome,
      effectiveTaxRate,
      harvestingCandidates,
      potentialTaxSavings,
    };
  }, [holdings, syncedTenureMap, totalValue]);

  const copyTaxReport = () => {
    const lines = [
      '═══ STOCKIQ PRO: INDIAN CAPITAL GAINS & TAX AUDIT ═══',
      `Portfolio Value: ${fmtINR(totalValue)}`,
      `Net Unrealized P&L: ${fmtINR(taxAnalysis.netGain)}`,
      '---------------------------------------------------',
      `Short-Term Capital Gains (STCG @ 20%): ${fmtINR(taxAnalysis.netStcgProfit)} -> Tax: ${fmtINR(taxAnalysis.stcgTax)}`,
      `Long-Term Capital Gains (LTCG @ 12.5%): ${fmtINR(taxAnalysis.netLtcgProfit)}`,
      `  - ₹1.25L Exemption Used: ${fmtINR(taxAnalysis.exemptionUsed)} / ₹1,25,000`,
      `  - Taxable LTCG: ${fmtINR(taxAnalysis.taxableLtcg)} -> Tax: ${fmtINR(taxAnalysis.ltcgTax)}`,
      `Total Estimated Tax: ${fmtINR(taxAnalysis.totalTaxLiability)} (Effective: ${taxAnalysis.effectiveTaxRate.toFixed(1)}%)`,
      `Net Take-Home Capital: ${fmtINR(taxAnalysis.netTakeHome)}`,
      '---------------------------------------------------',
      `Tax-Loss Harvesting Potential: Save up to ${fmtINR(taxAnalysis.potentialTaxSavings)} in taxes before March 31!`,
      '═══════════════════════════════════════════════════',
    ];
    navigator.clipboard.writeText(lines.join('\n'));
    setCopiedPlan(true);
    setTimeout(() => setCopiedPlan(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Top Banner / Tax Overview */}
      <div className="rounded-2xl bg-gradient-to-br from-amber-950/40 via-[#0b0f17] to-indigo-950/30 border border-amber-500/20 p-5 sm:p-6 backdrop-blur-md shadow-2xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-5 border-b border-white/[0.08]">
          <div className="flex items-center gap-3.5">
            <div className="h-11 w-11 rounded-2xl bg-amber-500/20 border border-amber-500/40 flex items-center justify-center text-amber-400 shadow-inner">
              <Scale className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base sm:text-lg font-black text-white tracking-wide">
                  Capital Gains Tax &amp; Exemption Optimizer
                </h3>
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-300 font-bold border border-amber-500/30">
                  Budget 2024 Regime
                </span>
                <InfoBadge infoKey="tax_optimizer" />
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                Evaluates Section 111A (STCG @ 20%) and Section 112A (LTCG @ 12.5% with ₹1.25 Lakh annual exemption)
              </p>
            </div>
          </div>

          <button
            onClick={copyTaxReport}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-white/[0.04] border border-white/[0.1] text-xs font-bold text-slate-200 hover:text-white hover:border-amber-500/50 transition cursor-pointer self-start md:self-auto"
          >
            {copiedPlan ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5 text-amber-400" />}
            {copiedPlan ? 'Report Copied!' : 'Copy Tax Memo'}
          </button>
        </div>

        {/* 4 Outcome Tax Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5 pt-5">
          {/* Estimated Tax Liability */}
          <div className="p-4 rounded-xl bg-rose-500/[0.06] border border-rose-500/25 space-y-1">
            <span className="text-[10px] font-bold text-rose-300 uppercase tracking-wider block">
              Estimated Total Tax
            </span>
            <p className="text-xl sm:text-2xl font-black text-rose-400 tracking-tight">
              {fmtINR(taxAnalysis.totalTaxLiability)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              Effective Rate: {taxAnalysis.effectiveTaxRate.toFixed(1)}% of net profit
            </span>
          </div>

          {/* ₹1.25L LTCG Exemption */}
          <div className="p-4 rounded-xl bg-emerald-500/[0.06] border border-emerald-500/25 space-y-1">
            <span className="text-[10px] font-bold text-emerald-300 uppercase tracking-wider block">
              ₹1.25L Exemption Used
            </span>
            <p className="text-xl sm:text-2xl font-black text-emerald-300 tracking-tight">
              {fmtINR(taxAnalysis.exemptionUsed)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              {fmtINR(taxAnalysis.exemptionRemaining)} remaining tax-free capacity
            </span>
          </div>

          {/* STCG Breakdown */}
          <div className="p-4 rounded-xl bg-amber-500/[0.06] border border-amber-500/25 space-y-1">
            <span className="text-[10px] font-bold text-amber-300 uppercase tracking-wider block">
              Short-Term Tax (20%)
            </span>
            <p className="text-xl sm:text-2xl font-black text-white tracking-tight">
              {fmtINR(taxAnalysis.stcgTax)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              On {fmtINR(taxAnalysis.netStcgProfit)} net short-term gains
            </span>
          </div>

          {/* After-Tax Take-Home */}
          <div className="p-4 rounded-xl bg-indigo-500/[0.06] border border-indigo-500/25 space-y-1">
            <span className="text-[10px] font-bold text-indigo-300 uppercase tracking-wider block">
              Net Take-Home Value
            </span>
            <p className="text-xl sm:text-2xl font-black text-indigo-300 tracking-tight">
              {fmtINR(taxAnalysis.netTakeHome)}
            </p>
            <span className="text-[10px] text-slate-400 block pt-0.5">
              Net liquidation cash post-tax
            </span>
          </div>
        </div>
      </div>

      {/* Tax-Loss Harvesting Alert & Exemption Advice Banner */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Tax Loss Harvesting Shield */}
        <div className="rounded-2xl bg-[#0b0f17] border border-rose-500/30 p-4 sm:p-5 space-y-3">
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-lg bg-rose-500/20 border border-rose-500/30 flex items-center justify-center text-rose-400">
              <Zap className="h-4 w-4" />
            </div>
            <div>
              <h4 className="text-xs sm:text-sm font-bold text-white">
                Tax-Loss Harvesting Shield
              </h4>
              <p className="text-[11px] text-slate-400">
                Offset profitable gains before March 31
              </p>
            </div>
          </div>

          <div className="p-3 rounded-xl bg-black/40 border border-white/[0.05] space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-300">Potential Tax Savings:</span>
              <span className="font-black text-emerald-400 text-sm">{fmtINR(taxAnalysis.potentialTaxSavings)}</span>
            </div>
            <p className="text-[11px] text-slate-400">
              You have {taxAnalysis.harvestingCandidates.length} underwater positions. Liquidating eligible loss positions can immediately wipe out up to {fmtINR(taxAnalysis.potentialTaxSavings)} in real tax payments.
            </p>
          </div>
        </div>

        {/* LTCG Exemption Maximizer */}
        <div className="rounded-2xl bg-[#0b0f17] border border-emerald-500/30 p-4 sm:p-5 space-y-3">
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-lg bg-emerald-500/20 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <Award className="h-4 w-4" />
            </div>
            <div>
              <h4 className="text-xs sm:text-sm font-bold text-white">
                ₹1.25 Lakh Annual Exemption Maximizer
              </h4>
              <p className="text-[11px] text-slate-400">
                Section 112A Tax-Free Threshold
              </p>
            </div>
          </div>

          <div className="p-3 rounded-xl bg-black/40 border border-white/[0.05] space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-300">Exemption Progress:</span>
              <span className="font-bold text-slate-200">
                {fmtINR(taxAnalysis.exemptionUsed)} / ₹1,25,000
              </span>
            </div>
            {/* Progress bar */}
            <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-emerald-500 to-teal-400"
                style={{ width: `${Math.min(100, (taxAnalysis.exemptionUsed / LTCG_EXEMPTION) * 100)}%` }}
              />
            </div>
            <p className="text-[11px] text-slate-400">
              {taxAnalysis.exemptionRemaining > 0
                ? `You can harvest up to ${fmtINR(taxAnalysis.exemptionRemaining)} in Long-Term gains before financial year end with zero tax penalty.`
                : '100% of your annual ₹1.25 Lakh exemption is utilized. Additional LTCG is taxed at 12.5%.'}
            </p>
          </div>
        </div>
      </div>

      {/* Holdings Tax Classification & Tenure Switcher Table */}
      <div className="rounded-2xl bg-[#0b0f17] border border-white/[0.08] overflow-hidden shadow-xl">
        <div className="px-4 py-3.5 border-b border-white/[0.06] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">
              Holdings Tax Classification &amp; Holding Period
            </h4>
            <p className="text-[11px] text-slate-400">
              Toggle between Short-Term (&lt; 1Y @ 20%) and Long-Term (&ge; 1Y @ 12.5%) for each asset
            </p>
          </div>

          {/* Quick Bulk Toggles */}
          <div className="flex items-center gap-2 self-start sm:self-auto">
            <button
              onClick={() => setAllTenure(true)}
              className="px-2.5 py-1 rounded-lg bg-white/[0.04] border border-white/[0.08] text-[11px] font-semibold text-slate-300 hover:text-white cursor-pointer"
            >
              All Long-Term (&ge;1Y)
            </button>
            <button
              onClick={() => setAllTenure(false)}
              className="px-2.5 py-1 rounded-lg bg-white/[0.04] border border-white/[0.08] text-[11px] font-semibold text-slate-300 hover:text-white cursor-pointer"
            >
              All Short-Term (&lt;1Y)
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-[11px] min-w-[640px]">
            <thead>
              <tr className="border-b border-white/[0.04] bg-white/[0.01]">
                {['Stock', 'Current Value', 'Gain / Loss', 'Holding Tenure', 'Tax Rate', 'Est. Tax'].map(h => (
                  <th key={h} className="px-3.5 py-2.5 text-left text-[9px] text-slate-400 font-bold uppercase tracking-wider">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.03]">
              {taxAnalysis.classifiedHoldings.map(h => {
                const isProfit = h.pnl >= 0;
                const estTax = isProfit
                  ? (h.isLTCG ? h.pnl * LTCG_RATE : h.pnl * STCG_RATE)
                  : 0;

                return (
                  <tr key={h.ticker} className="hover:bg-white/[0.02] transition">
                    <td className="px-3.5 py-2.5">
                      <span className="font-bold text-white block leading-tight">{h.ticker.replace('.NS', '').replace('.BO', '')}</span>
                      {h.company_name && (
                        <span className="text-[9px] text-slate-500 block truncate max-w-[140px]">{h.company_name}</span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 font-mono text-slate-200">
                      {fmtINR(h.curr_value)}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <span className={`font-mono font-bold ${isProfit ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {isProfit ? '+' : ''}{fmtINR(h.pnl)} ({fmtPct(h.pnl_pct ?? (h.cost_basis > 0 ? (h.pnl / h.cost_basis) * 100 : 0))})
                      </span>
                    </td>
                    <td className="px-3.5 py-2.5">
                      <button
                        onClick={() => toggleTenure(h.ticker)}
                        className={`px-2.5 py-1 rounded-lg text-xs font-bold transition cursor-pointer flex items-center gap-1.5 ${
                          h.isLTCG
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                            : 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                        }`}
                        title="Click to toggle holding period"
                      >
                        <Clock className="h-3 w-3" />
                        {h.isLTCG ? 'Long-Term (≥ 1Y)' : 'Short-Term (< 1Y)'}
                      </button>
                    </td>
                    <td className="px-3.5 py-2.5 font-mono font-bold text-slate-300">
                      {h.isLTCG ? '12.5%' : '20.0%'}
                    </td>
                    <td className="px-3.5 py-2.5 font-mono">
                      {isProfit ? (
                        <span className="text-rose-400 font-bold">~{fmtINR(estTax)}</span>
                      ) : (
                        <span className="text-emerald-400 font-bold">Harvest Shield</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
