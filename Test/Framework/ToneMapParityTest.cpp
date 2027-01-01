// K-49 S1 measurement harness: tone curves and exposure, measured not judged.
//
// The renderer currently tones four different ways at once, so every HDR
// brightness claim in the open work is curve-dependent (design doc sec 1/sec 2). This
// file holds a CPU reference for *every* curve the renderer uses today plus
// both S2 candidates, and expresses every difference in RGBA8 levels, so that
// the A1/A2 choice at the S2 kickoff is taken from numbers instead of taste.
//
// Design: docs/architecture/tonemap-exposure-unification.md
//   sec 1   the four call sites (their path:line is printed in every table header)
//   sec 2   the disagreement table reproduced and asserted below
//   sec 5_1 this harness (the only part checkable headless)
//   sec 7_1 the curve is deliberately NOT decided here; both candidates are always
//        measured in the same batch, never one side first
//
// Test-only: no production translation unit includes this file.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool ok, const std::string& what, const std::string& detail = std::string())
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        printf("FAIL: %s", what.c_str());
        if (!detail.empty())
        {
            printf(" [%s]", detail.c_str());
        }
        printf("\n");
    }
}

// ---------------------------------------------------------------------------
// Mirror of Asset/Shaders/HLSL/functions.h.hlsl:213-217 (gamma_correction).
// Kept in double so the reference does not add error of its own; the float
// column below is what the shader actually computes.
// ---------------------------------------------------------------------------
double GammaEncode(double value)
{
    return std::pow(value < 0.0 ? 0.0 : value, 1.0 / 2.2);
}

// ---------------------------------------------------------------------------
// Curves. `exposure` is inert on the two current curves: the call sites cannot
// reach a value today (design sec 1), which is exactly what the S1 plumbing adds.
// ---------------------------------------------------------------------------

// reinhard_tone_mapping, functions.h.hlsl:202. In use at pbr.frag.hlsl:156.
double CurveReinhard(double /*exposure*/, double c)
{
    return c / (c + 1.0);
}

// exposure_tone_mapping, functions.h.hlsl:207, with the hard-coded 1.0f turned
// into a parameter. Also candidate A2 (design sec 3 A2). In use at
// skybox.frag.hlsl:19, basic.frag.hlsl:133 and BasicLit.mgefx:151.
double CurveExposure(double exposure, double c)
{
    return 1.0 - std::exp(-c * exposure);
}

// Candidate A1 (design sec 3 A1): extended Reinhard with a white point w,
// c*(1 + c/w^2)/(1 + c), saturating at 1 once c*exposure reaches w.
double CurveExtendedReinhard(double exposure, double c, double w)
{
    const double s = c * exposure;
    const double v = s * (1.0 + s / (w * w)) / (1.0 + s);
    return v > 1.0 ? 1.0 : v;
}

struct Candidate
{
    std::string name;
    bool underScreen; // false = a curve in use today, reported but not screened
    std::function<double(double exposure, double c)> tone;
};

std::vector<Candidate> MakeCandidates()
{
    std::vector<Candidate> candidates;
    candidates.push_back(Candidate{std::string("reinhard(current)"), false,
                                   [](double e, double c) { return CurveReinhard(e, c); }});
    candidates.push_back(Candidate{std::string("exposure(current)"), false,
                                   [](double e, double c) { return CurveExposure(e, c); }});
    for (double w : std::vector<double>{1.0, 2.0, 4.0, 8.0, 16.0})
    {
        candidates.push_back(Candidate{"A1 w=" + std::to_string(static_cast<int>(w)), true,
                                       [w](double e, double c) {
                                           return CurveExtendedReinhard(e, c, w);
                                       }});
    }
    candidates.push_back(Candidate{std::string("A2"), true,
                                   [](double e, double c) { return CurveExposure(e, c); }});
    return candidates;
}

// ---------------------------------------------------------------------------
// Difference metric. The frame colour target is LDR RGBA8 (design sec 1), so the
// unit of interest is one 8-bit code. The primary metric is continuous
// (255 * |a - b| after gamma) so it matches the 1.5-level tolerance already
// used by the six-sky-direction check; the quantized code delta is reported
// alongside because that is what a screenshot can actually show.
// ---------------------------------------------------------------------------
double LevelsDelta(double toneA, double toneB)
{
    return 255.0 * std::fabs(GammaEncode(toneA) - GammaEncode(toneB));
}

double ToCode(double tone)
{
    const double encoded = GammaEncode(tone);
    if (!(encoded > 0.0))
    {
        return 0.0;
    }
    return std::floor((encoded > 1.0 ? 1.0 : encoded) * 255.0 + 0.5);
}

double CodeDelta(double toneA, double toneB)
{
    return std::fabs(ToCode(toneA) - ToCode(toneB));
}

// The sec 2 ladder. 0.05 and 2.0 are the two anchors the review asked to keep in
// the table: the deepest shadow row (where the curves agree) and the peak row
// (the worst disagreement).
struct Row
{
    double c;
    double docReinhard;
    double docExposure;
    double docDeltaAfterGamma;
    double docLevels;
};

const std::vector<Row>& DocTable()
{
    static const std::vector<Row> table = {
        {0.05, 0.0476, 0.0488, 0.0027, 0.7},
        {0.10, 0.0909, 0.0952, 0.0071, 1.8},
        {0.20, 0.1667, 0.1813, 0.0172, 4.4},
        {0.50, 0.3333, 0.3935, 0.0475, 12.1},
        {1.00, 0.5000, 0.6321, 0.0821, 20.9},
        {2.00, 0.6667, 0.8647, 0.1044, 26.6},
        {4.00, 0.8000, 0.9817, 0.0881, 22.5},
        {10.0, 0.9091, 1.0000, 0.0424, 10.8},
    };
    return table;
}

// Tolerance for reproducing the published table: the doc rounds to 4 decimals
// in linear space and 1 decimal for levels.
const double kLinearTol = 5e-5;
const double kLevelsTol = 0.06;

// Project tolerance for a rendered sky direction, in RGBA8 levels.
const double kParityTolerance = 1.5;

// The range the image actually lives in (design sec 2: shadow anchor to peak
// anchor). Curve properties are asserted here; above it the harness only
// reports where discrimination is lost.
const double kWorkLo = 0.05;
const double kWorkHi = 2.0;

struct Site
{
    std::string path;
    int line;
    std::string curve;
    std::function<double(double exposure, double c)> tone;
};

std::vector<Site> MakeSites()
{
    return {
        Site{"Asset/Shaders/HLSL/pbr.frag.hlsl", 156, "reinhard",
             [](double e, double c) { return CurveReinhard(e, c); }},
        Site{"Asset/Shaders/HLSL/skybox.frag.hlsl", 19, "exposure",
             [](double e, double c) { return CurveExposure(e, c); }},
        Site{"Asset/Shaders/HLSL/basic.frag.hlsl", 133, "exposure",
             [](double e, double c) { return CurveExposure(e, c); }},
        Site{"Asset/Effects/BasicLit.mgefx", 151, "exposure",
             [](double e, double c) { return CurveExposure(e, c); }},
    };
}

// ---------------------------------------------------------------------------
// 1. The published disagreement table is a claim; check it rather than trust it.
// ---------------------------------------------------------------------------
void CheckPublishedTable()
{
    printf("\n== 1. design doc sec 2 reproduced from the CPU reference ==\n");
    printf("| linear c | reinhard | exposure | delta after gamma | delta in RGBA8 levels |\n");
    printf("| --- | --- | --- | --- | --- |\n");
    for (const Row& row : DocTable())
    {
        const double r = CurveReinhard(1.0, row.c);
        const double e = CurveExposure(1.0, row.c);
        const double afterGamma = std::fabs(GammaEncode(e) - GammaEncode(r));
        const double levels = 255.0 * afterGamma;
        printf("| %.2f | %.4f | %.4f | %.4f | %.1f |\n", row.c, r, e, afterGamma, levels);
        Check(std::fabs(r - row.docReinhard) <= kLinearTol, "sec 2 reinhard column",
              std::to_string(row.c));
        Check(std::fabs(e - row.docExposure) <= kLinearTol, "sec 2 exposure column",
              std::to_string(row.c));
        Check(std::fabs(afterGamma - row.docDeltaAfterGamma) <= kLinearTol,
              "sec 2 delta-after-gamma column", std::to_string(row.c));
        Check(std::fabs(levels - row.docLevels) <= kLevelsTol, "sec 2 levels column",
              std::to_string(row.c));
    }

    // The two anchors the S2 baseline has to carry, as assertions: the shadow
    // row sits inside the 1.5-level tolerance (the curves genuinely converge in
    // deep shadow) and the peak row is many times outside it (the disagreement
    // this card exists to remove).
    const double dark = LevelsDelta(CurveReinhard(1.0, 0.05), CurveExposure(1.0, 0.05));
    const double peak = LevelsDelta(CurveReinhard(1.0, 2.0), CurveExposure(1.0, 2.0));
    Check(dark <= kParityTolerance, "dark anchor c=0.05 inside tolerance",
          std::to_string(dark));
    Check(peak >= 10.0 * kParityTolerance, "peak anchor c=2.0 far outside tolerance",
          std::to_string(peak));
    printf("anchors: c=0.05 -> %.2f levels (tolerance %.1f), c=2.0 -> %.2f levels (%.1fx)\n",
           dark, kParityTolerance, peak, peak / kParityTolerance);
}

// ---------------------------------------------------------------------------
// 2. sec 5_1 property battery, every candidate, both current curves included.
// ---------------------------------------------------------------------------
std::vector<double> WorkingLadder()
{
    std::vector<double> ladder;
    ladder.push_back(0.0);
    for (int i = 0; i <= 2000; ++i)
    {
        const double t = static_cast<double>(i) / 2000.0;
        ladder.push_back(std::pow(10.0, -2.0 + t * 4.0)); // 0.01 .. 100
    }
    return ladder;
}

// Section 2a. Two different claims live here and conflating them would hide
// both. The first is a baseline fact about the curves in use today: the PBR
// site's curve cannot respond to exposure at all, because nothing reaches it
// (design sec 1). That is why the exposure battery in 2b is a screen on the S2
// candidates and is not applied to today's Reinhard site - asserting it there
// would only describe a defect this card exists to remove.
void CheckCurrentCurveFacts()
{
    printf("\n== 2a. baseline facts about the curves in use today ==\n");
    const std::vector<double> ladder = WorkingLadder();
    double reinhardBest = 0.0;
    double exposureBest = 0.0;
    for (double e : std::vector<double>{0.25, 0.5, 1.0, 2.0, 4.0})
    {
        for (double c : ladder)
        {
            reinhardBest =
                std::max(reinhardBest, CodeDelta(CurveReinhard(2.0 * e, c), CurveReinhard(e, c)));
            exposureBest = std::max(exposureBest,
                                    CodeDelta(CurveExposure(2.0 * e, c), CurveExposure(e, c)));
        }
    }
    printf("doubling exposure moves the reinhard site by at most %.0f RGBA8 codes\n", reinhardBest);
    printf("doubling exposure moves the exposure site by at most %.0f RGBA8 codes\n", exposureBest);
    Check(reinhardBest == 0.0, "reinhard site is exposure-invariant: no engine value reaches it",
          std::to_string(reinhardBest));
    Check(exposureBest >= 1.0, "exposure site does respond to exposure",
          std::to_string(exposureBest));
}

// Section 2b. The screen every S2 candidate has to pass, measured over the
// working range for exposure in {0.5, 1, 2}:
//   tonemap(0) = 0, monotone in linear and after gamma, no band inversion once
//   quantized to RGBA8, doubling exposure never darkens anywhere, and doubling
//   exposure is visible (>= 1 code) inside every decade of the working range.
// That last clause is what stops a candidate that is clipped flat across the
// image from claiming "exposure is shared": a white point low enough to clip a
// whole decade is screened out here, with the measurement recorded rather than
// quietly dropped, because it is the reason to prefer a larger w at S2.
struct Verdict
{
    std::string name;
    bool underScreen = false;
    bool zero = true;
    bool monotone = true;
    bool monotoneGamma = true;
    bool noBandInversion = true;
    bool neverDarkens = true;
    bool exposureVisible = true;
    double worstBandCodes = 0.0;
    double minDecadeCodes = 1e9;

    bool Passes() const
    {
        return zero && monotone && monotoneGamma && noBandInversion && neverDarkens &&
               exposureVisible;
    }
};

std::vector<Verdict> ScreenCandidates(const std::vector<double>& ladder)
{
    const double exposures[] = {0.5, 1.0, 2.0};
    std::vector<Verdict> verdicts;
    for (const Candidate& cand : MakeCandidates())
    {
        Verdict v;
        v.name = cand.name;
        v.underScreen = cand.underScreen;
        v.zero = std::fabs(cand.tone(1.0, 0.0)) < 1e-12;

        double prev = cand.tone(1.0, 0.0);
        double prevEncoded = GammaEncode(prev);
        double prevCode = ToCode(prev);
        for (double c : ladder)
        {
            const double value = cand.tone(1.0, c);
            const double encoded = GammaEncode(value);
            const double code = ToCode(value);
            if (value + 1e-12 < prev)
            {
                v.monotone = false;
            }
            if (encoded + 1e-12 < prevEncoded)
            {
                v.monotoneGamma = false;
            }
            if (code < prevCode)
            {
                v.noBandInversion = false;
                v.worstBandCodes = std::max(v.worstBandCodes, prevCode - code);
            }
            prev = value;
            prevEncoded = encoded;
            prevCode = code;
        }

        for (double e : exposures)
        {
            for (double c : ladder)
            {
                if (cand.tone(2.0 * e, c) + 1e-12 < cand.tone(e, c))
                {
                    v.neverDarkens = false;
                }
            }
            for (int decade = -2; decade < 1; ++decade) // 0.01..0.1, 0.1..1, 1..10
            {
                const double lo = std::max(kWorkLo, std::pow(10.0, decade));
                const double hi = std::min(kWorkHi, std::pow(10.0, decade + 1));
                if (lo >= hi)
                {
                    continue;
                }
                double bestCodes = 0.0;
                for (double c : ladder)
                {
                    if (c < lo || c > hi)
                    {
                        continue;
                    }
                    bestCodes = std::max(bestCodes,
                                         CodeDelta(cand.tone(2.0 * e, c), cand.tone(e, c)));
                }
                v.minDecadeCodes = std::min(v.minDecadeCodes, bestCodes);
                if (bestCodes < 1.0)
                {
                    v.exposureVisible = false;
                }
            }
        }
        verdicts.push_back(v);
    }
    return verdicts;
}

void CheckCurveProperties()
{
    CheckCurrentCurveFacts();

    printf("\n== 2b. sec 5_1 screen (working range %.2f .. %.2f, e in {0.5, 1, 2}) ==\n", kWorkLo,
           kWorkHi);
    printf("| candidate | tonemap(0)=0 | monotone | monotone after gamma | no band inversion |"
           " 2e never darkens | 2e visible every decade | min d codes | screened |\n");
    printf("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");

    const std::vector<Verdict> verdicts = ScreenCandidates(WorkingLadder());
    int screenedIn = 0;
    int a1ScreenedIn = 0;
    bool a2ScreenedIn = false;
    for (const Verdict& v : verdicts)
    {
        printf("| %s | %s | %s | %s | %s | %s | %s | %.2f | %s |\n", v.name.c_str(),
               v.zero ? "yes" : "NO", v.monotone ? "yes" : "NO",
               v.monotoneGamma ? "yes" : "NO", v.noBandInversion ? "yes" : "NO",
               v.neverDarkens ? "yes" : "NO",
               v.underScreen ? (v.exposureVisible ? "yes" : "NO") : "n/a", v.minDecadeCodes,
               v.underScreen ? (v.Passes() ? "PASS" : "screened out") : "baseline");

        // These five hold for the current curves too; they are properties of the
        // math, not of a candidate choice.
        Check(v.zero, "tonemap(0)=0", v.name);
        Check(v.monotone, "monotone in linear tone space", v.name);
        Check(v.monotoneGamma, "monotone after gamma", v.name);
        Check(v.noBandInversion, "no band inversion after RGBA8 quantization",
              v.name + " worst=" + std::to_string(v.worstBandCodes));
        Check(v.neverDarkens, "tonemap(c, 2e) never darkens", v.name);

        if (!v.underScreen)
        {
            continue;
        }
        if (v.Passes())
        {
            ++screenedIn;
            if (v.name.rfind("A1", 0) == 0)
            {
                ++a1ScreenedIn;
            }
            if (v.name == "A2")
            {
                a2ScreenedIn = true;
            }
        }
    }

    // Structural guarantees the S2 baseline needs, asserted instead of assumed:
    // the screen must leave at least one A1 white point standing (otherwise the
    // whole A branch is not implementable as specified) and A2 must stand.
    Check(a2ScreenedIn, "A2 stands the screen");
    Check(a1ScreenedIn >= 1, "at least one A1 white point stands the screen",
          std::to_string(a1ScreenedIn));
    Check(screenedIn >= 2, "screen leaves at least two candidates to compare",
          std::to_string(screenedIn));
    printf("Candidates marked \"screened out\" are kept in the table on purpose: a white\n"
           "point that clips a whole decade of the working range is evidence for a larger\n"
           "w at the S2 kickoff, not a row to delete.\n");

    // Structural guard on the A1 formula: with the white point pushed to
    // infinity, extended Reinhard must collapse onto the current Reinhard
    // curve. Catches a mistyped w term, which otherwise just "looks fine".
    for (double c : std::vector<double>{0.05, 0.2, 1.0, 2.0})
    {
        Check(std::fabs(CurveExtendedReinhard(1.0, c, 1e6) - CurveReinhard(1.0, c)) < 1e-3,
              "A1 collapses to Reinhard as w -> infinity", std::to_string(c));
    }
}

// ---------------------------------------------------------------------------
// 3. Where each candidate stops separating neighbouring radiance into distinct
// 8-bit codes. Reported, not asserted: this discriminates between candidates,
// it is not a gate.
// ---------------------------------------------------------------------------
void ReportHeadroom()
{
    printf("\n== 3. highlight headroom (first c whose RGBA8 code saturates at 255) ==\n");
    printf("| candidate | e=0.5 | e=1 | e=2 | float32 e=0.5 | float32 e=1 | float32 e=2 |\n");
    printf("| --- | --- | --- | --- | --- | --- | --- |\n");
    for (const Candidate& cand : MakeCandidates())
    {
        auto firstSaturated = [&cand](double exposure, bool useFloat) {
            for (int i = 0; i <= 4000; ++i)
            {
                const double c = 0.05 + (i / 4000.0) * (1024.0 - 0.05);
                double code;
                if (useFloat)
                {
                    const float v = static_cast<float>(cand.tone(exposure, c));
                    const float g = std::pow(v, 1.0f / 2.2f);
                    code = std::floor(g * 255.0f + 0.5f);
                }
                else
                {
                    code = ToCode(cand.tone(exposure, c));
                }
                if (code >= 255.0)
                {
                    return c;
                }
            }
            return 1024.0;
        };
        printf("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n", cand.name.c_str(),
               firstSaturated(0.5, false), firstSaturated(1.0, false),
               firstSaturated(2.0, false), firstSaturated(0.5, true), firstSaturated(1.0, true),
               firstSaturated(2.0, true));
    }
    printf("The float32 columns are the shader's own precision. They are reported, not\n"
           "asserted: libm differences between the CI platforms are enough to move the\n"
           "last sample, and this number only has to say roughly where a curve stops\n"
           "separating neighbouring radiance into distinct 8-bit codes.\n");
}

// ---------------------------------------------------------------------------
// 4. Per-site deviation from today's look, both candidates in the same batch
// (single-side-first is out of bounds per sec 7_1 and the review of 2027-01-01).
// ---------------------------------------------------------------------------
void ReportSiteDeviations()
{
    printf("\n== 4. per-site deviation from the current curve, working range, e=1 ==\n");

    const std::vector<double> ladder = WorkingLadder();
    const Candidate a1{std::string("A1 w=4"), true,
                       [](double e, double c) { return CurveExtendedReinhard(e, c, 4.0); }};
    const Candidate a2{std::string("A2"), true,
                       [](double e, double c) { return CurveExposure(e, c); }};

    printf("\n| site (path:line) | curve today | mean dA1 | max dA1 | mean dA2 | max dA2 |\n");
    printf("| --- | --- | --- | --- | --- | --- |\n");
    double totalA1 = 0.0, totalA2 = 0.0;
    for (const Site& site : MakeSites())
    {
        double sumA1 = 0.0, maxA1 = 0.0, sumA2 = 0.0, maxA2 = 0.0;
        int n = 0;
        for (double c : ladder)
        {
            if (c < kWorkLo || c > kWorkHi)
            {
                continue;
            }
            const double now = site.tone(1.0, c);
            const double dA1 = LevelsDelta(now, a1.tone(1.0, c));
            const double dA2 = LevelsDelta(now, a2.tone(1.0, c));
            sumA1 += dA1;
            sumA2 += dA2;
            maxA1 = std::max(maxA1, dA1);
            maxA2 = std::max(maxA2, dA2);
            ++n;
        }
        Check(n > 0, "site deviation ladder non-empty", site.path);
        totalA1 += sumA1 / n;
        totalA2 += sumA2 / n;
        printf("| %s:%d | %s | %.2f | %.2f | %.2f | %.2f |\n", site.path.c_str(), site.line,
               site.curve.c_str(), sumA1 / n, maxA1, sumA2 / n, maxA2);
    }
    printf("sum of the four site means: A1 w=4 = %.2f levels, A2 = %.2f levels\n", totalA1, totalA2);
    printf("That sum is unweighted and is NOT the S2 criterion. The design's prediction (sec 3)\n"
           "is about pixel coverage - PBR covers more of the image than sky - and coverage can\n"
           "only come from a real frame, which is sec 5_4. What this table can settle here is\n"
           "the shape of the cost: A2 leaves the three exposure sites exactly as they are and\n"
           "moves only the PBR site, while A1 moves every site and moves the exposure sites more\n"
           "than it moves the PBR site. Both candidates are in the same batch by requirement.\n");
    printf("The A1 columns use w=4; sec 3 leaves w itself to be settled from this table and the\n"
           "screen in 2b at the S2 kickoff. A2 at e=1 is by construction identical to the curve\n"
           "the three exposure sites already run, so their A2 columns must read 0.00.\n");
    for (const Site& site : MakeSites())
    {
        if (site.curve == "exposure")
        {
            for (double c : std::vector<double>{0.05, 0.5, 2.0})
            {
                Check(CodeDelta(site.tone(1.0, c), a2.tone(1.0, c)) == 0.0,
                      "A2 keeps the exposure sites unchanged",
                      site.path + " c=" + std::to_string(c));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. The E10 discriminator: one radiance reaching the screen as sky and as a
// perfect mirror of sky. Today the two routes use different curves; after
// unification they must be the same number.
// ---------------------------------------------------------------------------
void CheckDiscriminator()
{
    printf("\n== 5. E10 discriminator (sky route vs mirror route) ==\n");
    printf("gate for S2: |delta| <= 2.00 RGBA8 levels after unification (design sec 5_2)\n");
    printf("\n| radiance L | today (skybox:19 vs pbr:156) | A1 w=4 | A2 |\n");
    printf("| --- | --- | --- | --- |\n");
    for (double L : std::vector<double>{0.5, 1.0, 2.0, 4.0})
    {
        const double today = LevelsDelta(CurveExposure(1.0, L), CurveReinhard(1.0, L));
        const double a1 = LevelsDelta(CurveExtendedReinhard(1.0, L, 4.0),
                                      CurveExtendedReinhard(1.0, L, 4.0));
        const double a2 = LevelsDelta(CurveExposure(1.0, L), CurveExposure(1.0, L));
        printf("| %.2f | %.2f | %.2f | %.2f |\n", L, today, a1, a2);
        Check(today > 2.0, "today's two routes disagree", std::to_string(L));
        Check(a1 == 0.0, "A1 parity by construction", std::to_string(L));
        Check(a2 == 0.0, "A2 parity by construction", std::to_string(L));
    }
    printf("The A1/A2 columns are zero by construction (one shared function) and are not\n"
           "the acceptance number: sec 5_2 measures them on a real frame with the renderer's\n"
           "own camera, and that is the <=2-level gate. This table only fixes what today's\n"
           "disagreement is, so the post-unification delta has a baseline.\n");
}

} // namespace

int main()
{
    printf("ToneMapParityTest - K-49 S1 measurement harness\n");
    printf("curves: Asset/Shaders/HLSL/functions.h.hlsl:202-217\n");
    printf("sites (path:line, curve):\n");
    for (const Site& site : MakeSites())
    {
        printf("  %s:%d  %s\n", site.path.c_str(), site.line, site.curve.c_str());
    }

    CheckPublishedTable();
    CheckCurveProperties();
    ReportHeadroom();
    ReportSiteDeviations();
    CheckDiscriminator();

    printf("\nToneMapParityTest: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
