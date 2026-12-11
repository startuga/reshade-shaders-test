// =================================================================================================
// Physical HDR Color Grader — Multi-Space Reference Color Science Pipeline (HDR / SDR)
// =================================================================================================
//
// Design Philosophy: Mathematical Accuracy and Perceptual Fidelity Over Fast Approximations.
//
// Instead of forcing every grading operation through a single compromised RGB/HSV/Lab space, this
// shader routes each operation through the exact color space designed by modern color science
// (cataloged on color-space.io) for that physical or perceptual task — in full IEEE 754 float32,
// single-pass (~0 MB VRAM), stacking cleanly with spatial filters across D3D9..D3D12/GL/Vulkan:
//
//   Stage 1 — Exact Display EOTF -> Absolute Physical Light (CIE XYZ in nits):
//             IEC 61966-2-1 sRGB / Gamma 2.2 / BT.1886 2.4, 5th-order dual-end log1p/expm1
//             stabilized ST 2084 PQ (piconits..10,000 nits), ITU-R BT.2100 HLG, scRGB FP16.
//   Stage 2 — Physical Optics & Physiological White Balance (Linear CIE XYZ + CIE CAT16 / Bradford):
//             Exact EV-stop exposure + Kang (2002) Planckian locus (2000..25000 K) anchored exactly
//             at D65 + Ohno (2014) orthogonal CIE 1960 UCS Duv tint normal.
//   Stage 3 — Wide-Gamut Photometric Log Tonal Grading (DaVinci Wide Gamut + DaVinci Intermediate
//             OR ACEScg AP1 + ACEScct, plus optional ACES 1.3 Reference Gamut Compression):
//             Stop-based S-curve contrast around configurable 18% mid-gray pivot, smooth toe &
//             shoulder, and 5 C-infinity EV-stop HDR zones (Blacks/Shadows/Midtones/Highlights/Speculars).
//   Stage 4 — Perceptual Appearance Sculpting (Simplified Hellwig 2022 / CAM16-UCS OR Safdar JzAzBz):
//             Constant-(J, h) Colorfulness & Skin-Protected Vibrance, exact Hellwig-Stolitzka-Fairchild
//             (2022) Fourier Helmholtz-Kohlrausch (H-K) Subtractive Film Density, 6-Vector C2
//             partition-of-unity Color Slice (R/Y/G/C/B/M), constant-luminance Split Toning, and
//             ACES 2.0-style highlight path-to-white chroma roll-off.
//   Stage 5 — Optional Perceptual HDR Peak Tone Mapping (Exact Bypass When Off):
//             ITU-R BT.2390 Cubic Hermite EETF, ACES 2.0-style Michaelis-Menten J-only tone scale,
//             or C-Infinity Anchored Shoulder (zero shadow/midtone shift, 0.00 deg perceptual hue error).
//   Stage 6 — Exact Volumetric Constant-(J', h) 12-Iteration Adaptive Soft-Knee Gamut Mapping
//             (0 LSB shift on unchanged primaries; Rec.709 / Display P3 / Rec.2020 / Unrestricted scRGB),
//             stabilized output encoding + zero-mean TPDF 8/10-bit dithering + Studio HDR Diagnostics.
//
// References:
//   [1] CIE 248:2022 / C. Li et al., "Comprehensive color solutions: CAM16, CAT16, and CAM16-UCS,"
//       Color Research & Application, vol. 42, no. 6, pp. 703-718, 2017.
//   [2] L. Hellwig, D. Stolitzka, and M. D. Fairchild, "Extending CIECAM02 and CAM16 for the
//       Helmholtz-Kohlrausch effect," Color Research & Application, 2022 (basis of ACES 2.0 JMh).
//   [3] M. Safdar, G. Cui, Y. J. Kim, and M. R. Luo, "Perceptually uniform color space for image
//       signals including high dynamic range and wide gamut (JzAzBz)," Optics Express, 2017.
//   [4] Blackmagic Design, "Wide Gamut Intermediate DaVinci Resolve," Technical White Paper, 2020.
//   [5] Academy of Motion Picture Arts & Sciences, ACES S-2016-001 (ACEScct), S-2021-002 (RGC),
//       and ACES 2.0 Output Transform Architecture (JMh Michaelis-Menten tone scale).
//   [6] ITU-R Report BT.2390 / BT.2408 (HDR EETF Hermite spline & 203-nit reference white).
//   [7] B. Kang et al. (2002) Planckian locus & Y. Ohno (2014) CIE 1960 UCS CCT / Duv geometry.
//   [8] color-space.io verified color science reference & ReShade FX Reference.
// =================================================================================================

// Exact un-filtered texel fetch across ReShade 4.x / 5.x / 6.x and D3D9..D3D12 / OpenGL / Vulkan
#if (__RENDERER__ == 0x9000)
    #define _PHDRG_FETCH(s, p, sz) tex2Dlod(s, float4((float2(p) + 0.5f) / float2(sz), 0.0f, 0.0f))
    #define _PHDRG_PIXEL_COORD(vpos, uv, sz) clamp(int2(floor((uv) * float2(sz))), int2(0, 0), (sz) - 1)
#elif defined(__RESHADE__) && (__RESHADE__ < 50000)
    #define _PHDRG_FETCH(s, p, sz) tex2Dfetch(s, int4(p, 0, 0))
    #define _PHDRG_PIXEL_COORD(vpos, uv, sz) clamp(int2((vpos).xy), int2(0, 0), (sz) - 1)
#else
    #define _PHDRG_FETCH(s, p, sz) tex2Dfetch(s, int2(p), 0)
    #define _PHDRG_PIXEL_COORD(vpos, uv, sz) clamp(int2((vpos).xy), int2(0, 0), (sz) - 1)
#endif

// -------------------------------------------------------------------------------------------------
// Category 0: Color Pipeline & Scientific Models
// -------------------------------------------------------------------------------------------------

uniform int WorkingLogSpace <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "Wide-Gamut Working Log Space";
    ui_tooltip = "DaVinci Wide Gamut + Intermediate (Recommended): Encompasses >100% of Rec.2020 & P3\n"
                 "  with zero negative channels during grading (18% gray = 0.336, smooth linear shadow toe).\n"
                 "ACEScg (AP1) + ACEScct: Academy cinema VFX standard (18% gray = 0.413, classic film toe).";
    ui_type = "combo";
    ui_items = "DaVinci Wide Gamut + Intermediate (Recommended)\0ACEScg (AP1) + ACEScct\0";
> = 0;

uniform int PerceptualSpace <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "Perceptual Appearance Space";
    ui_tooltip = "Hellwig 2022 / CAM16-UCS (Recommended): CIE CAT16 + Michaelis-Menten retinal compression\n"
                 "  with tight 1.06/0.96/1.06 isoluminance, exact constant chromaticity, and H-K film density.\n"
                 "Safdar JzAzBz (HDR/WCG): PQ-based HDR perceptual space with strong blue/yellow hue linearity.";
    ui_type = "combo";
    ui_items = "Hellwig 2022 / CAM16-UCS (Recommended)\0Safdar JzAzBz (HDR/WCG)\0";
> = 0;

uniform int ChromaticAdaptation <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "White Balance Chromatic Adaptation";
    ui_tooltip = "CIE CAT16 (CIE 248:2022 Recommended): Modern physiological cone adaptation transform.\n"
                 "Bradford (Classic): Traditional ICC / ACES linear von Kries cone transform.";
    ui_type = "combo";
    ui_items = "CIE CAT16 (Recommended)\0Bradford (Classic)\0";
> = 0;

uniform float CAM16_UCS_Compression <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "CAM16 Highlight Compression (c1)";
    ui_tooltip = "Shapes CAM16-UCS J' = ((1+c1)*J)/(1+c1*J) (J'(RefWhite) == 1.0 always; active in CAM16-UCS):\n"
                 "  0.00 = Pure ACES 2.0 / Hellwig J (calmest HDR highlights)\n"
                 "  0.30 = Default (balanced HDR highlight restraint matching JzAzBz)\n"
                 "  0.70 = Classic Li et al. (2017) CAM16-UCS.";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 0.70;
    ui_step = 0.01;
> = 0.30;

uniform bool EnableACES13RGC <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "ACES 1.3 Reference Gamut Compression (Pre)";
    ui_tooltip = "Applies exact ACES S-2021-002 Reference Gamut Compression in AP1 before grading to pull\n"
                 "extreme narrow-band LED/neon out-of-gamut spikes smoothly inside the working gamut.";
> = false;

uniform float MasterBlend <
    ui_category = "0. Color Pipeline & Models";
    ui_label = "Master Grade Blend";
    ui_tooltip = "Blends the graded output with the untouched original frame (0.0 = exact bypass).";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 1.00;
    ui_step = 0.01;
> = 1.00;

// -------------------------------------------------------------------------------------------------
// Category 1: Physical Optics & White Balance (Linear XYZ / CAT16)
// -------------------------------------------------------------------------------------------------

uniform float ExposureEV <
    ui_category = "1. Optics & White Balance";
    ui_label = "Exposure (EV Stops)";
    ui_tooltip = "Exact photometric exposure multiplication (2^EV) in linear light — identical to camera\n"
                 "shutter/aperture stops with exact chromaticity preservation across 0..10,000 nits.";
    ui_type = "slider";
    ui_min = -4.00;
    ui_max = 4.00;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

uniform float TemperatureK <
    ui_category = "1. Optics & White Balance";
    ui_label = "Color Temperature (Planckian CCT)";
    ui_tooltip = "Physiological white balance along the Kang (2002) Planckian locus anchored at exact D65.\n"
                 "6500 K = exact neutral identity; > 6500 K warms (amber); < 6500 K cools (blue).";
    ui_type = "slider";
    ui_min = 2000.0;
    ui_max = 25000.0;
    ui_step = 25.0;
    ui_units = " K";
> = 6500.0;

uniform float TintDuv <
    ui_category = "1. Optics & White Balance";
    ui_label = "Tint (Orthogonal CIE 1960 Duv)";
    ui_tooltip = "Steps strictly perpendicular to the Planckian locus in CIE 1960 UCS (Ohno 2014 geometry).\n"
                 "0.0 = exact neutral; Positive = Magenta; Negative = Green (zero white luminance drift).";
    ui_type = "slider";
    ui_min = -0.050;
    ui_max = 0.050;
    ui_step = 0.0005;
> = 0.000;

// -------------------------------------------------------------------------------------------------
// Category 2: Photometric Log Tone & 5-Zone HDR Wheels (DWG / ACEScct)
// -------------------------------------------------------------------------------------------------

uniform float Contrast <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "Photometric Log Contrast";
    ui_tooltip = "Stop-based contrast in DaVinci Intermediate / ACEScct log space around the Pivot.\n"
                 "1.00 = exact neutral; > 1.00 expands tonal contrast; < 1.00 softens contrast.";
    ui_type = "slider";
    ui_min = 0.25;
    ui_max = 2.00;
    ui_step = 0.005;
> = 1.00;

uniform float ContrastPivotEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "Contrast Pivot (EV vs 18% Gray)";
    ui_tooltip = "Shifts the tonal anchor of Contrast, Toe, and Shoulder in physical stops relative to\n"
                 "18% middle gray (0.0 EV = 18 nits SDR / 36.5 nits HDR).";
    ui_type = "slider";
    ui_min = -2.00;
    ui_max = 2.00;
    ui_step = 0.02;
    ui_units = " EV";
> = 0.00;

uniform float ShadowToe <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "Shadow Toe (S-Curve Roll-Off)";
    ui_tooltip = "Smooth C-infinity shadow shaping below Pivot in log space.\n"
                 "Positive = anchors/deepens dark shadow toe; Negative = opens deep shadows gently.";
    ui_type = "slider";
    ui_min = -0.50;
    ui_max = 0.50;
    ui_step = 0.005;
> = 0.00;

uniform float HighlightShoulder <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "Highlight Shoulder (Filmic Roll-Off)";
    ui_tooltip = "Smooth C-infinity highlight compression above Pivot in log space.\n"
                 "Positive = gentle filmic highlight roll-off; Negative = expands bright highlight punch.";
    ui_type = "slider";
    ui_min = -0.50;
    ui_max = 0.50;
    ui_step = 0.005;
> = 0.00;

uniform float BlackLift <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "Black Floor / Toe Offset";
    ui_tooltip = "Fine deep-black adjustment in log space (weighted exclusively to deep shadows <= 0 EV).\n"
                 "Positive = lifts deep blacks (cinematic matte); Negative = deepens black floor.";
    ui_type = "slider";
    ui_min = -0.15;
    ui_max = 0.15;
    ui_step = 0.002;
> = 0.00;

uniform float ZoneBlacksEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "HDR Zone: Blacks (<-2.0 EV)";
    ui_tooltip = "Dedicated deep-shadow EV exposure zone smoothly ramping in below -2.0 EV\n"
                 "(preserves exact 0.0 nit OLED pure black while shaping near-black shadow detail).";
    ui_type = "slider";
    ui_min = -2.50;
    ui_max = 2.50;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

uniform float ZoneShadowsEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "HDR Zone: Shadows (-2.2 EV)";
    ui_tooltip = "Smooth Gaussian EV-stop exposure adjustment centered 2.2 stops below 18% mid-gray.";
    ui_type = "slider";
    ui_min = -2.50;
    ui_max = 2.50;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

uniform float ZoneMidtonesEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "HDR Zone: Midtones (0.0 EV)";
    ui_tooltip = "Smooth Gaussian EV-stop exposure adjustment centered at 18% middle gray.";
    ui_type = "slider";
    ui_min = -2.50;
    ui_max = 2.50;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

uniform float ZoneHighlightsEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "HDR Zone: Highlights (+2.2 EV)";
    ui_tooltip = "Smooth Gaussian EV-stop exposure adjustment centered near diffuse paper white.";
    ui_type = "slider";
    ui_min = -2.50;
    ui_max = 2.50;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

uniform float ZoneSpecularsEV <
    ui_category = "2. Photometric Tone & HDR Zones";
    ui_label = "HDR Zone: Speculars (> Paper White)";
    ui_tooltip = "Dedicated HDR specular exposure control smoothly ramping in above paper white\n"
                 "(203..10,000 nits) while leaving shadows and midtones completely untouched.";
    ui_type = "slider";
    ui_min = -3.00;
    ui_max = 2.00;
    ui_step = 0.01;
    ui_units = " EV";
> = 0.00;

// -------------------------------------------------------------------------------------------------
// Category 3: Perceptual Appearance & Film Density (Hellwig 2022 / CAM16-UCS / JzAzBz)
// -------------------------------------------------------------------------------------------------

uniform float Colorfulness <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Perceptual Colorfulness (Chroma)";
    ui_tooltip = "Scales perceptual chroma at exact constant lightness J' and constant hue h.\n"
                 "1.00 = exact neutral; 0.00 = exact perceptual luminance monochrome; > 1.00 enriches color.";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 2.00;
    ui_step = 0.01;
> = 1.00;

uniform float Vibrance <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Perceptual Vibrance";
    ui_tooltip = "Chroma-weighted perceptual saturation boost: enriches muted/mid-chroma tones while\n"
                 "protecting already-saturated primaries and skin hues from clipping.";
    ui_type = "slider";
    ui_min = -1.00;
    ui_max = 1.00;
    ui_step = 0.01;
> = 0.00;

uniform float SkinToneProtection <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Skin-Tone Protection (Vibrance / Chroma)";
    ui_tooltip = "Shields the perceptual skin-tone hue band (~51 deg CAM16 / ~60 deg JzAzBz) when\n"
                 "boosting Colorfulness (> 1.0) or Vibrance (> 0.0) so faces stay natural.";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 1.00;
    ui_step = 0.01;
> = 0.50;

uniform float SubtractiveFilmDensity <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Hellwig H-K Subtractive Film Density";
    ui_tooltip = "Uses the exact Hellwig-Stolitzka-Fairchild (2022) Fourier Helmholtz-Kohlrausch curve\n"
                 "H_dep(h) * C^0.587 to add photochemical film dye weight.\n"
                 "Positive = deepens rich saturated colors (Kodak 2383 look, non-neon reds/blues/cyans);\n"
                 "Negative = brightens saturated hues.";
    ui_type = "slider";
    ui_min = -0.50;
    ui_max = 1.00;
    ui_step = 0.01;
> = 0.00;

uniform float HighlightDesaturation <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Highlight Path-to-White Desaturation";
    ui_tooltip = "ACES 2.0-style smooth chroma roll-off above paper white and along the tone-mapped shoulder\n"
                 "so bright speculars transition naturally toward luminous white (0.00 = exact off).";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 1.00;
    ui_step = 0.01;
> = 0.00;

uniform float ChromaPreservation <
    ui_category = "3. Perceptual Color & Film Density";
    ui_label = "Chroma Proportionality (Tone/Density)";
    ui_tooltip = "Controls how opponent chroma scales when lightness changes during Film Density, Color Slice\n"
                 "Density, or Perceptual Tone Mapping (1.00 = exact constant chromaticity in CAM16-UCS).";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 1.25;
    ui_step = 0.01;
> = 1.00;

// -------------------------------------------------------------------------------------------------
// Category 4: 6-Vector Perceptual Color Slice (C2 Partition-of-Unity R / Y / G / C / B / M)
// -------------------------------------------------------------------------------------------------

uniform float SliceRedHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Red — Hue Shift";        ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceRedChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Red — Chroma";           ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceRedDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Red — Density (+Deep)";  ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

uniform float SliceYelHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Yellow — Hue Shift";     ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceYelChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Yellow — Chroma";        ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceYelDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Yellow — Density";       ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

uniform float SliceGrnHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Green — Hue Shift";      ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceGrnChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Green — Chroma";         ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceGrnDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Green — Density";        ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

uniform float SliceCynHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Cyan — Hue Shift";       ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceCynChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Cyan — Chroma";          ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceCynDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Cyan — Density";         ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

uniform float SliceBluHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Blue — Hue Shift";       ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceBluChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Blue — Chroma";          ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceBluDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Blue — Density";         ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

uniform float SliceMagHue      < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Magenta — Hue Shift";    ui_type = "slider"; ui_min = -30.0; ui_max = 30.0; ui_step = 0.25; ui_units = " deg"; > = 0.0;
uniform float SliceMagChroma   < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Magenta — Chroma";       ui_type = "slider"; ui_min = -1.00; ui_max = 1.00; ui_step = 0.01; > = 0.0;
uniform float SliceMagDensity  < ui_category = "4. 6-Vector Color Slice (R/Y/G/C/B/M)"; ui_category_closed = true; ui_label = "Magenta — Density";      ui_type = "slider"; ui_min = -0.50; ui_max = 0.50; ui_step = 0.01; > = 0.0;

// -------------------------------------------------------------------------------------------------
// Category 5: Perceptual Constant-Luminance Split Toning
// -------------------------------------------------------------------------------------------------

uniform float SplitShadowHue <
    ui_category = "5. Perceptual Split Toning";
    ui_category_closed = true;
    ui_label = "Shadow Tint Hue";
    ui_tooltip = "Perceptual opponent hue angle (210 deg = filmic teal/cyan-blue).";
    ui_type = "slider";
    ui_min = 0.0;
    ui_max = 360.0;
    ui_step = 1.0;
    ui_units = " deg";
> = 210.0;

uniform float SplitShadowStrength <
    ui_category = "5. Perceptual Split Toning";
    ui_category_closed = true;
    ui_label = "Shadow Tint Strength";
    ui_tooltip = "Constant-luminance opponent chromatic push in shadows (tapers smoothly to 0 at pure black).";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 0.50;
    ui_step = 0.005;
> = 0.00;

uniform float SplitHighlightHue <
    ui_category = "5. Perceptual Split Toning";
    ui_category_closed = true;
    ui_label = "Highlight Tint Hue";
    ui_tooltip = "Perceptual opponent hue angle (42 deg = golden warm amber).";
    ui_type = "slider";
    ui_min = 0.0;
    ui_max = 360.0;
    ui_step = 1.0;
    ui_units = " deg";
> = 42.0;

uniform float SplitHighlightStrength <
    ui_category = "5. Perceptual Split Toning";
    ui_category_closed = true;
    ui_label = "Highlight Tint Strength";
    ui_tooltip = "Constant-luminance opponent chromatic push in bright midtones & highlights.";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 0.50;
    ui_step = 0.005;
> = 0.00;

uniform float SplitBalanceEV <
    ui_category = "5. Perceptual Split Toning";
    ui_category_closed = true;
    ui_label = "Split Balance (EV vs 18% Gray)";
    ui_tooltip = "Shifts the crossover luminance between Shadow Tint and Highlight Tint in stops.";
    ui_type = "slider";
    ui_min = -2.00;
    ui_max = 2.00;
    ui_step = 0.05;
    ui_units = " EV";
> = 0.00;

// -------------------------------------------------------------------------------------------------
// Category 6: Perceptual HDR Peak Tone Mapping
// -------------------------------------------------------------------------------------------------

uniform int ToneMappingMode <
    ui_category = "6. Perceptual HDR Tone Mapping";
    ui_category_closed = true;
    ui_label = "HDR Peak Tone Mapping Mode";
    ui_tooltip = "Off (Exact Bypass): Leaves peak luminance range untouched.\n"
                 "ITU-R BT.2390 Hermite EETF: Official broadcast HDR mastering roll-off in perceptual PQ\n"
                 "  intensity with C1 knee KS = 1.5*maxLum - 0.5 (preserves hue & 1:1 shadows/midtones).\n"
                 "ACES 2.0 Michaelis-Menten (J-Only): Smooth C-infinity rational perceptual tone scale\n"
                 "  pinned strictly at 18% mid-gray with zero notorious-six hue skews.\n"
                 "C-Infinity Anchored Shoulder (Perceptual): Flat-join C-infinity highlight shoulder\n"
                 "  pinned 100% untouched <= 18% gray (~99% paper white preserved at 1000n HDR) with\n"
                 "  infinite-order smoothness and exact 0.00 deg CAM16-UCS / JzAzBz hue preservation.";
    ui_type = "combo";
    ui_items = "Off (Exact Bypass)\0ITU-R BT.2390 Hermite EETF (Perceptual)\0ACES 2.0 Michaelis-Menten (J-Only Perceptual)\0C-Infinity Anchored Shoulder (Perceptual)\0";
> = 0;

uniform float SourcePeakNits <
    ui_category = "6. Perceptual HDR Tone Mapping";
    ui_category_closed = true;
    ui_label = "Source Mastering Peak (BT.2390)";
    ui_tooltip = "Nominal mastering ceiling of the incoming HDR content (used by ITU-R BT.2390 EETF).";
    ui_type = "slider";
    ui_min = 100.0;
    ui_max = 10000.0;
    ui_step = 50.0;
    ui_units = " nits";
> = 4000.0;

uniform float TargetDisplayPeakNits <
    ui_category = "6. Perceptual HDR Tone Mapping";
    ui_category_closed = true;
    ui_label = "Target Display Peak Luminance";
    ui_tooltip = "Maximum luminance of your target display (e.g., 100 nits SDR, 600-1000 nits OLED HDR).";
    ui_type = "slider";
    ui_min = 80.0;
    ui_max = 4000.0;
    ui_step = 10.0;
    ui_units = " nits";
> = 1000.0;

uniform float ToneMapMidSlope <
    ui_category = "6. Perceptual HDR Tone Mapping";
    ui_category_closed = true;
    ui_label = "Mid-Gray Slope (ACES 2.0 Mode)";
    ui_tooltip = "Exact log-log slope at 18% middle gray for the Michaelis-Menten perceptual tone scale\n"
                 "(1.00 = exact neutral midtone contrast; 1.10-1.25 = subtle cinema S-curve).";
    ui_type = "slider";
    ui_min = 0.80;
    ui_max = 1.35;
    ui_step = 0.01;
> = 1.00;

uniform float CInfinityShoulderStrength <
    ui_category = "6. Perceptual HDR Tone Mapping";
    ui_category_closed = true;
    ui_label = "Shoulder Compression (C-Infinity Mode)";
    ui_tooltip = "Controls highlight roll-off onset above 18% middle gray for C-Infinity Anchored Shoulder\n"
                 "(1.00 = tightest paper-white preservation; 1.50 = balanced PsychoV31 default;\n"
                 "2.00-4.00 = softer, earlier highlight compression). Exact 1:1 identity <= 18% gray.";
    ui_type = "slider";
    ui_min = 1.00;
    ui_max = 4.00;
    ui_step = 0.05;
> = 1.50;

// -------------------------------------------------------------------------------------------------
// Category 7: Gamut Mapping, Output & SDR/HDR Calibration
// -------------------------------------------------------------------------------------------------

uniform int GamutMappingMode <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "Volumetric Gamut Mapping Mode";
    ui_tooltip = "Soft Roll-Off: 12-iteration constant-(J', h) direct C1 hyperbolic soft-knee starting at\n"
                 "  Gamut Soft-Knee Threshold (100% untouched below threshold, smooth roll-off above).\n"
                 "Hard Boundary: Exact constant-(J', h) projection onto target RGB gamut boundary.\n"
                 "Linear RGB Luminance-Preserving: Fast desaturation toward luminance Y.\n"
                 "Unrestricted Wide Gamut: Preserves full physical wide gamut (Rec.709/P3/Rec.2020/ACES AP0,\n"
                 "  signed violet LMS & unrestricted nits) on scRGB while preventing Y < 0 or imaginary pixels.";
    ui_type = "combo";
    ui_items = "Soft Roll-Off (Direct Knee)\0Hard Boundary (Constant J', h)\0Linear RGB Luminance-Preserving\0Unrestricted Wide Gamut (scRGB Physical AP0)\0";
> = 0;

uniform int TargetGamutOverride <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "Target Limiting Gamut";
    ui_tooltip = "Auto matches backbuffer space (Rec.709 for SDR, Rec.2020 for HDR10/HLG/scRGB).\n"
                 "Selecting Display P3 softly constrains HDR colors inside P3 (ideal for OLED monitors).";
    ui_type = "combo";
    ui_items = "Auto (Match Color Space)\0Rec.709 (sRGB)\0Display P3 (DCI-P3 D65)\0Rec.2020 (BT.2020)\0";
> = 0;

uniform float GamutSoftKnee <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "Gamut Soft-Knee Threshold";
    ui_tooltip = "Fraction of target gamut chroma radius where smooth C1 soft roll-off begins (Mode 0 only).\n"
                 "Colors below this threshold stay 100% untouched; lower = earlier filmic compression,\n"
                 "higher = tighter toward Hard Boundary (requires active grade or TargetGamutOverride).";
    ui_type = "slider";
    ui_min = 0.30;
    ui_max = 0.98;
    ui_step = 0.01;
> = 0.85;

uniform bool EnableOutputDithering <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "TPDF Output Dithering (8/10-bit)";
    ui_tooltip = "Zero-mean Triangular PDF (+/- 1 LSB) dithering on 8-bit and 10-bit integer backbuffers.\n"
                 "Automatically disabled on 16-bit floating-point (scRGB) and exact neutral bypass.";
> = true;

uniform int ColorSpaceOverride <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "Color Space Mode";
    ui_tooltip = "Auto reads ReShade BUFFER_COLOR_SPACE (0/1=SDR, 2=scRGB, 3=HDR10 PQ, 4=HDR10 HLG).";
    ui_type = "combo";
    ui_items = "Auto (BUFFER_COLOR_SPACE)\0SDR (sRGB / Rec.709)\0HDR (scRGB FP16)\0HDR10 (ST 2084 PQ / Rec.2020)\0HDR10 (BT.2100 HLG / Rec.2020)\0";
> = 0;

uniform int SDRTransferFunction <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "SDR Transfer Function";
    ui_type = "combo";
    ui_items = "Exact IEC 61966-2-1 sRGB\0Pure Power Gamma 2.2\0BT.1886 / Gamma 2.4\0";
> = 0;

uniform float SDRWhiteNits <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "SDR Reference White (nits)";
    ui_type = "slider";
    ui_min = 80.0;
    ui_max = 400.0;
    ui_step = 1.0;
    ui_units = " nits";
> = 100.0;

uniform float HDRPaperWhiteNits <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "HDR Reference Paper White (nits)";
    ui_tooltip = "Diffuse reference white for HDR calibration (ITU-R BT.2408 = 203 nits).";
    ui_type = "slider";
    ui_min = 80.0;
    ui_max = 500.0;
    ui_step = 1.0;
    ui_units = " nits";
> = 203.0;

uniform float HLGPeakNits <
    ui_category = "7. Gamut Mapping & SDR/HDR Output";
    ui_category_closed = true;
    ui_label = "HLG Nominal Display Peak (nits)";
    ui_type = "slider";
    ui_min = 400.0;
    ui_max = 4000.0;
    ui_step = 50.0;
    ui_units = " nits";
> = 1000.0;

// -------------------------------------------------------------------------------------------------
// Category 8: Studio HDR Diagnostics & Comparison
// -------------------------------------------------------------------------------------------------

uniform int DiagnosticView <
    ui_category = "8. Studio Diagnostics & Comparison";
    ui_category_closed = true;
    ui_label = "Studio Diagnostic Scope";
    ui_tooltip = "Normal Output: Final graded SDR/HDR image.\n"
                 "HDR False Color (Nit Zones): Purple <0.1n, Navy <5n, Teal <18% gray, Green ~18% gray,\n"
                 "  Gray 18%..White, Yellow 100-203n, Orange 203-400n, Red 400-1000n, Magenta 1000-4000n, White >4000n.\n"
                 "Wide-Gamut Excursion Map: Gray = inside Rec.709, Cyan = P3-only, Yellow = Rec.2020-only, Red = >Rec.2020.\n"
                 "Clipping Zebra: Blue = crushed black (<=0), Red = peak clipped (>= TargetPeak).\n"
                 "Perceptual Chroma / H-K Map: Brightness shows normalized perceptual colorfulness C_norm.";
    ui_type = "combo";
    ui_items = "Normal Output\0HDR False Color (Nit Zones)\0Wide-Gamut Excursion Map (709 / P3 / 2020)\0Clipping Zebra (Black Crush & Peak Clip)\0Perceptual Chroma Map\0";
> = 0;

uniform bool SplitScreenCompare <
    ui_category = "8. Studio Diagnostics & Comparison";
    ui_category_closed = true;
    ui_label = "Split-Screen Before / After";
    ui_tooltip = "Shows original untouched frame on the left and graded output on the right.";
> = false;

uniform float SplitPosition <
    ui_category = "8. Studio Diagnostics & Comparison";
    ui_category_closed = true;
    ui_label = "Split-Screen Position";
    ui_type = "slider";
    ui_min = 0.00;
    ui_max = 1.00;
    ui_step = 0.005;
> = 0.50;

// =================================================================================================
// Isolated Implementation Namespace (100% disjoint from all FastLocalLaplacian shaders)
// =================================================================================================
namespace PhysicalHDR_Grade
{
    // ---------------------------------------------------------------------------------------------
    // Verified 64-Bit Color Science Constants & Matrices (all inverse identities < 1e-9)
    // ---------------------------------------------------------------------------------------------

    static const float PI            = 3.141592653589793f;
    static const float TWO_PI        = 6.283185307179586f;
    static const float DEG_TO_RAD    = 0.017453292519943f;

    // SMPTE ST 2084 PQ exact rational constants
    static const float PQ_C1         = 0.8359375f;         // 3424 / 4096
    static const float PQ_ONE_M_C1   = 0.1640625f;         // 1 - c1 == 21 / 128
    static const float PQ_C2         = 18.8515625f;        // 2413 / 128
    static const float PQ_C3         = 18.6875f;           // 2392 / 128
    static const float PQ_K_NB       = 3.863901854f;       // (c2 - c1 * c3) / c1
    static const float PQ_M1         = 0.1593017578125f;   // 2610 / 16384
    static const float PQ_INV_M1     = 6.277394636015326f; // 16384 / 2610
    static const float PQ_M2         = 78.84375f;          // 2523 / 32
    static const float PQ_INV_M2     = 0.012683313515656f; // 32 / 2523
    static const float PQ_ZERO_FLOOR = 7.3095588959e-07f;  // c1^m2

    // Safdar et al. (2017) JzAzBz constants
    static const float JZ_P          = 134.034375f;        // 1.7 * 2523 / 32
    static const float JZ_INV_P      = 0.007460772656268f; // 1 / JZ_P
    static const float JZ_D          = -0.56f;
    static const float JZ_ONE_P_D    = 0.44f;              // 1 + d
    static const float JZ_D0         = 1.6295499532821566e-11f;
    static const float JZ_LMSP_ZERO  = 3.7035226210190005e-11f;
    static const float2 JZ_D65_LM    = float2(0.971797200f, 0.972264597f);
    static const float  JZ_D65_LMAVG = 0.972030898f;

    // CAM16 / Hellwig 2022 constants (c = 0.69 average surround, Yb/Yw = 0.2)
    static const float CAM_POW       = 0.42f;
    static const float CAM_INV_POW   = 2.380952380952381f; // 1 / 0.42
    static const float CAM_SEMI      = 27.13f;
    static const float CAM_CZ        = 1.329777380876419f; // 0.69 * (1.48 + sqrt(0.2))
    static const float CAM_INV_CZ    = 0.752005572041289f; // 1 / CAM_CZ

    // Blackmagic DaVinci Intermediate exact transfer parameters
    static const float DI_A          = 0.0075f;
    static const float DI_B          = 7.0f;
    static const float DI_C          = 0.07329248f;
    static const float DI_M          = 10.44426855f;
    static const float DI_LIN_CUT    = 0.00262409f;
    static const float DI_LOG_CUT    = 0.02740668f;

    // Academy ACEScct (S-2016-001) exact transfer parameters
    static const float ACCT_LIN_CUT  = 0.0078125f;
    static const float ACCT_LOG_CUT  = 0.155251141552511f;
    static const float ACCT_A        = 10.5402377416545f;
    static const float ACCT_B        = 0.0729055341958355f;

    // Academy ACES 1.3 Reference Gamut Compression (S-2021-002) exact parameters
    static const float3 RGC_THR      = float3(0.815f, 0.803f, 0.880f);
    static const float3 RGC_SCL      = float3(0.327301877f, 0.285938029f, 0.146821458f);
    static const float  RGC_PWR      = 1.2f;
    static const float  RGC_INV_PWR  = 0.833333333333333f;

    // Exact CIE D65 white point (0.3127, 0.3290) and Kang-to-D65 CIE 1960 UCS anchor offset
    static const float3 D65_XYZ      = float3(0.950455927f, 1.000000000f, 1.089057751f);
    static const float2 UV60_D65_OFF = float2(-0.002582972f, +0.001843030f);

    // ITU-R BT.2100 HLG & IEC 61966-2-1 sRGB constants
    static const float HLG_A           = 0.17883277f;
    static const float HLG_B           = 0.28466892f;
    static const float HLG_C           = 0.55991073f;
    static const float SRGB_LIN_THRESH = 0.00313066844f;
    static const float SRGB_ENC_THRESH = 0.04044823628f;

    // Exact CIE 1931 D65 RGB <-> XYZ Matrices (Rec.709, Display P3, Rec.2020, DaVinci Wide Gamut, ACES AP1)
    static const float3x3 M_REC709_TO_XYZ = float3x3(
        +4.123907993e-01f, +3.575843394e-01f, +1.804807884e-01f,
        +2.126390059e-01f, +7.151686788e-01f, +7.219231536e-02f,
        +1.933081872e-02f, +1.191947798e-01f, +9.505321522e-01f
    );
    static const float3x3 M_XYZ_TO_REC709 = float3x3(
        +3.240969942e+00f, -1.537383178e+00f, -4.986107603e-01f,
        -9.692436363e-01f, +1.875967502e+00f, +4.155505741e-02f,
        +5.563007970e-02f, -2.039769589e-01f, +1.056971514e+00f
    );

    static const float3x3 M_P3_TO_XYZ = float3x3(
        +4.865709486e-01f, +2.656676932e-01f, +1.982172852e-01f,
        +2.289745641e-01f, +6.917385218e-01f, +7.928691409e-02f,
        +0.000000000e+00f, +4.511338186e-02f, +1.043944369e+00f
    );
    static const float3x3 M_XYZ_TO_P3 = float3x3(
        +2.493496912e+00f, -9.313836179e-01f, -4.027107845e-01f,
        -8.294889696e-01f, +1.762664060e+00f, +2.362468584e-02f,
        +3.584583024e-02f, -7.617238927e-02f, +9.568845240e-01f
    );

    static const float3x3 M_REC2020_TO_XYZ = float3x3(
        +6.369580483e-01f, +1.446169036e-01f, +1.688809752e-01f,
        +2.627002120e-01f, +6.779980715e-01f, +5.930171647e-02f,
        +0.000000000e+00f, +2.807269305e-02f, +1.060985058e+00f
    );
    static const float3x3 M_XYZ_TO_REC2020 = float3x3(
        +1.716651188e+00f, -3.556707838e-01f, -2.533662814e-01f,
        -6.666843518e-01f, +1.616481237e+00f, +1.576854581e-02f,
        +1.763985745e-02f, -4.277061326e-02f, +9.421031212e-01f
    );

    static const float3x3 M_DWG_TO_XYZ = float3x3(
        +7.006223921e-01f, +1.487748151e-01f, +1.010587198e-01f,
        +2.741185109e-01f, +8.736318959e-01f, -1.477504068e-01f,
        -9.896291288e-02f, -1.378953251e-01f, +1.325915989e+00f
    );
    static const float3x3 M_XYZ_TO_DWG = float3x3(
        +1.516672042e+00f, -2.814780479e-01f, -1.469636332e-01f,
        -4.649171012e-01f, +1.251423776e+00f, +1.748846089e-01f,
        +6.484904707e-02f, +1.091393437e-01f, +7.614146215e-01f
    );

    // ACES AP1 (ACEScg / ACEScct) adapted to D65 via Bradford per ACES S-2014-004 (D65 -> [1,1,1])
    static const float3x3 M_AP1_TO_XYZ = float3x3(
        +6.522375419e-01f, +1.282361360e-01f, +1.699822492e-01f,
        +2.676721801e-01f, +6.743399888e-01f, +5.798783107e-02f,
        -5.381815766e-03f, +1.369060209e-03f, +1.093070506e+00f
    );
    static const float3x3 M_XYZ_TO_AP1 = float3x3(
        +1.660585326e+00f, -3.152955608e-01f, -2.415093276e-01f,
        -6.599260632e-01f, +1.608391470e+00f, +1.729859471e-02f,
        +9.002569138e-03f, -3.566876390e-03f, +9.136433128e-01f
    );

    // Exact CIE XYZ -> D65 ACES AP0 (encloses 100% of Rec.709, P3, Rec.2020 & CIE spectral locus; D65 -> [1,1,1])
    static const float3x3 M_XYZ_TO_AP0 = float3x3(
        +1.052238598e+00f, +0.000000000e+00f, -9.770996357e-05f,
        -4.914952197e-01f, +1.361106441e+00f, +9.736683557e-02f,
        +0.000000000e+00f, +0.000000000e+00f, +9.182249512e-01f
    );

    // CIE CAT16 (CIE 248:2022) & Bradford Chromatic Adaptation Matrices
    static const float3x3 M_CAT16 = float3x3(
        +4.012880000e-01f, +6.501730000e-01f, -5.146100000e-02f,
        -2.502680000e-01f, +1.204414000e+00f, +4.585400000e-02f,
        -2.079000000e-03f, +4.895200000e-02f, +9.531270000e-01f
    );
    static const float3x3 M_CAT16_INV = float3x3(
        +1.862067855e+00f, -1.011254631e+00f, +1.491867754e-01f,
        +3.875265432e-01f, +6.214474419e-01f, -8.973985168e-03f,
        -1.584149885e-02f, -3.412293803e-02f, +1.049964437e+00f
    );

    static const float3x3 M_BRADFORD = float3x3(
        +8.951000000e-01f, +2.664000000e-01f, -1.614000000e-01f,
        -7.502000000e-01f, +1.713500000e+00f, +3.670000000e-02f,
        +3.890000000e-02f, -6.850000000e-02f, +1.029600000e+00f
    );
    static const float3x3 M_BRADFORD_INV = float3x3(
        +9.869929055e-01f, -1.470542564e-01f, +1.599626517e-01f,
        +4.323052697e-01f, +5.183602715e-01f, +4.929122821e-02f,
        -8.528664575e-03f, +4.004282165e-02f, +9.684866958e-01f
    );

    // D65-normalized CAT16 LMS <-> XYZ & Hellwig 2022 / CAM16-UCS Linear Opponent Matrices
    static const float3x3 M_XYZ_TO_CAT16N = float3x3(
        +4.113514849e-01f, +6.664780133e-01f, -5.275153696e-02f,
        -2.462097372e-01f, +1.184883622e+00f, +4.511044675e-02f,
        -1.916153141e-03f, +4.511761834e-02f, +8.784691171e-01f
    );
    static const float3x3 M_CAT16N_TO_XYZ = float3x3(
        +1.816513402e+00f, -1.027923090e+00f, +1.618656148e-01f,
        +3.780459223e-01f, +6.316907291e-01f, -9.736651402e-03f,
        -1.545394541e-02f, -3.468538472e-02f, +1.139197081e+00f
    );

    static const float3x3 M_RA_TO_AAB = float3x3(
        +6.557377049e-01f, +3.278688525e-01f, +1.639344262e-02f,
        +1.000000000e+01f, -1.090909091e+01f, +9.090909091e-01f,
        +1.111111111e+00f, +1.111111111e+00f, -2.222222222e+00f
    );
    static const float3x3 M_AAB_TO_RA = float3x3(
        +1.000000000e+00f, +3.214540271e-02f, +2.052744120e-02f,
        +1.000000000e+00f, -6.350677120e-02f, -1.860299359e-02f,
        +1.000000000e+00f, -1.568068425e-02f, -4.490377762e-01f
    );

    // Safdar (2017) JzAzBz XYZ <-> LMS & LMS' <-> IzAzBz Matrices
    static const float3x3 M_JZ_XYZ_TO_LMS = float3x3(
        +6.742078380e-01f, +3.827993400e-01f, -4.757045800e-02f,
        +1.492841600e-01f, +7.396283400e-01f, +8.332730000e-02f,
        +7.094108000e-02f, +1.747680000e-01f, +6.709700200e-01f
    );
    static const float3x3 M_JZ_LMS_TO_XYZ = float3x3(
        +1.661373056e+00f, -9.145230923e-01f, +2.313620767e-01f,
        -3.250758740e-01f, +1.571847038e+00f, -2.182538319e-01f,
        -9.098281098e-02f, -3.127282905e-01f, +1.522766561e+00f
    );
    static const float3x3 M_JZ_LMSP_TO_IZAB = float3x3(
        +5.000000000e-01f, +5.000000000e-01f, +0.000000000e+00f,
        +3.524000000e+00f, -4.066708000e+00f, +5.427080000e-01f,
        +1.990760000e-01f, +1.096799000e+00f, -1.295875000e+00f
    );
    static const float3x3 M_JZ_IZAB_TO_LMSP = float3x3(
        +1.000000000e+00f, +1.386050433e-01f, +5.804731616e-02f,
        +1.000000000e+00f, -1.386050433e-01f, -5.804731616e-02f,
        +1.000000000e+00f, -9.601924203e-02f, -8.118918961e-01f
    );

    static const float3 LUMA_REC709  = float3(0.2126390059f, 0.7151686788f, 0.0721923154f);
    static const float3 LUMA_P3      = float3(0.2289745641f, 0.6917385218f, 0.0792869141f);
    static const float3 LUMA_REC2020 = float3(0.2627002120f, 0.6779980715f, 0.0593017165f);

    // Verified perceptual hue centers (degrees) for R, Y, G, C, B, M in CAM16-UCS & JzAzBz
    static const float HUE_CAM16[6]  = { 21.2f, 107.3f, 146.2f, 200.3f, 280.8f, 335.3f };
    static const float HUE_JZAZBZ[6] = { 35.3f,  99.1f, 137.0f, 208.9f, 264.1f, 322.3f };

    // ---------------------------------------------------------------------------------------------
    // BackBuffer Texture & Point-Filtered Sampler (Zero Intermediate Textures -> ~0 MB VRAM!)
    // ---------------------------------------------------------------------------------------------

    texture2D TexBackBuffer : COLOR;
    sampler2D SampBackBuffer
    {
        Texture = TexBackBuffer;
        MinFilter = POINT; MagFilter = POINT; MipFilter = POINT;
        AddressU = CLAMP; AddressV = CLAMP;
        SRGBTexture = false;
    };

    // ---------------------------------------------------------------------------------------------
    // Core Math Primitives & Dual-End Stabilized SMPTE ST 2084 PQ
    // ---------------------------------------------------------------------------------------------

    float SafePow(float x, float e)
    {
        return (x > 0.0f) ? pow(abs(x), e) : 0.0f;
    }

    float SmootherStep(float t)
    {
        t = saturate(t);
        return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    }

    int GetActiveColorSpace()
    {
    #if defined(BUFFER_COLOR_SPACE) && (BUFFER_COLOR_SPACE == 2)
        int cs = 2;
    #elif defined(BUFFER_COLOR_SPACE) && (BUFFER_COLOR_SPACE == 3)
        int cs = 3;
    #elif defined(BUFFER_COLOR_SPACE) && (BUFFER_COLOR_SPACE == 4)
        int cs = 4;
    #else
        int cs = 1;
    #endif
        if (ColorSpaceOverride > 0)
            cs = ColorSpaceOverride;
        return cs;
    }

    float GetReferenceWhiteNits(int cs)
    {
        return max((cs == 1) ? SDRWhiteNits : HDRPaperWhiteNits, 1.0f);
    }

    float3 SanitizeRGB(float3 c)
    {
    #if __RENDERER__ == 0x9000
        return clamp(c, -10000.0f, 10000.0f);
    #else
        uint3 expBits = asuint(c) & 0x7F800000u;
        return float3(
            (expBits.r == 0x7F800000u) ? 0.0f : c.r,
            (expBits.g == 0x7F800000u) ? 0.0f : c.g,
            (expBits.b == 0x7F800000u) ? 0.0f : c.b
        );
    #endif
    }

    // Interleaved Gradient Noise -> zero-mean TPDF (+/- 1 LSB) dithering
    float HashIGN(float2 p)
    {
        return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
    }

    float TPDFNoise(float2 p)
    {
        float u1 = HashIGN(p);
        float u2 = HashIGN(p + float2(17.0f, 31.0f));
        return (u1 - u2);
    }

    float StabilizedPQForwardChannel(float nitsVal, float expPow, float zeroFloor)
    {
        float x = SafePow(max(nitsVal, 0.0f) * 1.0e-4f, PQ_M1);
        float w = (PQ_K_NB * x) / (1.0f + PQ_C3 * x);
        float res;
        if (w < 0.05f)
        {
            float w2 = w * w;
            float ln1p = w - 0.5f * w2 + (1.0f / 3.0f) * w2 * w - 0.25f * w2 * w2 + 0.2f * w2 * w2 * w;
            res = zeroFloor * exp(expPow * ln1p);
        }
        else
        {
            float u = (PQ_ONE_M_C1 * (1.0f - x)) / (1.0f + PQ_C3 * x);
            if (abs(u) < 0.05f)
            {
                float u2 = u * u;
                float lnVal = -u - 0.5f * u2 - (1.0f / 3.0f) * u2 * u - 0.25f * u2 * u2 - 0.2f * u2 * u2 * u;
                res = exp(expPow * lnVal);
            }
            else
            {
                res = SafePow(max(1.0f - u, 0.0f), expPow);
            }
        }
        return res;
    }

    float StabilizedPQInverseChannel(float encodedVal, float invExpPow, float zeroFloor)
    {
        float res = 0.0f;
        if (encodedVal > zeroFloor)
        {
            float num;
            float den;
            if (encodedVal > 0.5f)
            {
                float t = log(encodedVal) * invExpPow;
                float t2 = t * t;
                float oneMinusVp = -t - 0.5f * t2 - (1.0f / 6.0f) * t2 * t - (1.0f / 24.0f) * t2 * t2;
                float vp = 1.0f - oneMinusVp;
                num = max(vp - PQ_C1, 0.0f);
                den = max(PQ_ONE_M_C1 + PQ_C3 * oneMinusVp, 1.0e-20f);
            }
            else if (encodedVal < zeroFloor * 128.0f)
            {
                float t = log(encodedVal / zeroFloor) * invExpPow;
                float t2 = t * t;
                float em1 = t + 0.5f * t2 + (1.0f / 6.0f) * t2 * t + (1.0f / 24.0f) * t2 * t2;
                num = max(PQ_C1 * em1, 0.0f);
                float oneMinusVp = PQ_ONE_M_C1 - num;
                den = max(PQ_ONE_M_C1 + PQ_C3 * oneMinusVp, 1.0e-20f);
            }
            else
            {
                float vp = SafePow(encodedVal, invExpPow);
                float oneMinusVp = 1.0f - vp;
                num = max(vp - PQ_C1, 0.0f);
                den = max(PQ_ONE_M_C1 + PQ_C3 * oneMinusVp, 1.0e-20f);
            }
            res = 10000.0f * SafePow(num / den, PQ_INV_M1);
        }
        return res;
    }

    float3 StabilizedPQForward3(float3 nitsVal, float expPow, float zeroFloor)
    {
        return float3(
            StabilizedPQForwardChannel(nitsVal.x, expPow, zeroFloor),
            StabilizedPQForwardChannel(nitsVal.y, expPow, zeroFloor),
            StabilizedPQForwardChannel(nitsVal.z, expPow, zeroFloor)
        );
    }

    float3 StabilizedPQInverse3(float3 encodedVal, float invExpPow, float zeroFloor)
    {
        return float3(
            StabilizedPQInverseChannel(encodedVal.x, invExpPow, zeroFloor),
            StabilizedPQInverseChannel(encodedVal.y, invExpPow, zeroFloor),
            StabilizedPQInverseChannel(encodedVal.z, invExpPow, zeroFloor)
        );
    }

    // ---------------------------------------------------------------------------------------------
    // Stage 1: Exact Display EOTF / Inverse-EOTF <-> Physical CIE XYZ (in nits)
    // ---------------------------------------------------------------------------------------------

    float SDRToLinearChannel(float u)
    {
        u = max(u, 0.0f);
        float res;
        if (SDRTransferFunction == 1)
            res = SafePow(u, 2.2f);
        else if (SDRTransferFunction == 2)
            res = SafePow(u, 2.4f);
        else
            res = (u <= SRGB_ENC_THRESH) ? (u / 12.92f) : SafePow((u + 0.055f) / 1.055f, 2.4f);
        return res;
    }

    float LinearToSDRChannel(float l)
    {
        l = max(l, 0.0f);
        float res;
        if (SDRTransferFunction == 1)
            res = SafePow(l, 1.0f / 2.2f);
        else if (SDRTransferFunction == 2)
            res = SafePow(l, 1.0f / 2.4f);
        else
            res = (l <= SRGB_LIN_THRESH) ? (l * 12.92f) : (1.055f * SafePow(l, 1.0f / 2.4f) - 0.055f);
        return res;
    }

    float3 SDRToLinear(float3 c)
    {
        return float3(SDRToLinearChannel(c.r), SDRToLinearChannel(c.g), SDRToLinearChannel(c.b));
    }

    float3 LinearToSDR(float3 c)
    {
        return float3(LinearToSDRChannel(c.r), LinearToSDRChannel(c.g), LinearToSDRChannel(c.b));
    }

    float HLGInverseOETFChannel(float e)
    {
        e = max(e, 0.0f);
        return (e <= 0.5f) ? ((e * e) / 3.0f) : ((exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0f);
    }

    float HLGOETFChannel(float es)
    {
        es = max(es, 0.0f);
        return (es <= (1.0f / 12.0f)) ? sqrt(3.0f * es) : (HLG_A * log(max(12.0f * es - HLG_B, 1.0e-20f)) + HLG_C);
    }

    float3 HLGToLinearNits(float3 hlg)
    {
        float3 es = float3(HLGInverseOETFChannel(hlg.r), HLGInverseOETFChannel(hlg.g), HLGInverseOETFChannel(hlg.b));
        float Lw = max(HLGPeakNits, 100.0f);
        float sysGamma = 1.2f + 0.42f * log10(Lw / 1000.0f);
        float Ys = dot(es, LUMA_REC2020);
        float scale = (Ys > 0.0f) ? (Lw * SafePow(Ys, sysGamma - 1.0f)) : 0.0f;
        return es * scale;
    }

    float3 LinearNitsToHLG(float3 nits2020)
    {
        float3 rgbD = max(nits2020, 0.0f);
        float Lw = max(HLGPeakNits, 100.0f);
        float sysGamma = 1.2f + 0.42f * log10(Lw / 1000.0f);
        float Yd = dot(rgbD, LUMA_REC2020);
        float invScale = (Yd > 0.0f) ? (SafePow(Yd / Lw, (1.0f - sysGamma) / sysGamma) / Lw) : 0.0f;
        float3 es = rgbD * invScale;
        return float3(HLGOETFChannel(es.r), HLGOETFChannel(es.g), HLGOETFChannel(es.b));
    }

    float3 BackBufferToXYZNits(float3 rawRgb, int cs)
    {
        rawRgb = SanitizeRGB(rawRgb);
        float3 xyz;
        if (cs == 2)
        {
            xyz = mul(M_REC709_TO_XYZ, rawRgb * 80.0f);
        }
        else if (cs == 3)
        {
            float3 nits2020 = StabilizedPQInverse3(saturate(rawRgb), PQ_INV_M2, PQ_ZERO_FLOOR);
            xyz = mul(M_REC2020_TO_XYZ, nits2020);
        }
        else if (cs == 4)
        {
            float3 nits2020 = HLGToLinearNits(saturate(rawRgb));
            xyz = mul(M_REC2020_TO_XYZ, nits2020);
        }
        else
        {
            float3 nits709 = SDRToLinear(saturate(rawRgb)) * max(SDRWhiteNits, 1.0f);
            xyz = mul(M_REC709_TO_XYZ, nits709);
        }
        return xyz;
    }

    float3 XYZNitsToBackBuffer(float3 xyzNits, int cs)
    {
        float3 outRgb;
        if (cs == 2)
        {
            outRgb = mul(M_XYZ_TO_REC709, xyzNits) * (1.0f / 80.0f);
        }
        else if (cs == 3)
        {
            float3 nits2020 = clamp(mul(M_XYZ_TO_REC2020, xyzNits), 0.0f, 10000.0f);
            outRgb = saturate(StabilizedPQForward3(nits2020, PQ_M2, PQ_ZERO_FLOOR));
        }
        else if (cs == 4)
        {
            float Lw = max(HLGPeakNits, 100.0f);
            float3 nits2020 = clamp(mul(M_XYZ_TO_REC2020, xyzNits), 0.0f, Lw);
            outRgb = saturate(LinearNitsToHLG(nits2020));
        }
        else
        {
            float whiteNits = max(SDRWhiteNits, 1.0f);
            float3 nits709 = clamp(mul(M_XYZ_TO_REC709, xyzNits), 0.0f, whiteNits);
            outRgb = saturate(LinearToSDR(nits709 / whiteNits));
        }
        return outRgb;
    }

    // ---------------------------------------------------------------------------------------------
    // Stage 2: Physical Optics & Physiological White Balance (Planckian + Ohno Duv + CAT16/Bradford)
    // ---------------------------------------------------------------------------------------------

    // Kang et al. (2002) Planckian locus mapped directly to CIE 1960 UCS (u, v) for 1667..25000 K
    float2 PlanckianUV60(float T)
    {
        T = clamp(T, 1667.0f, 25000.0f);
        float invT  = 1.0f / T;
        float invT2 = invT * invT;
        float invT3 = invT2 * invT;
        float x;
        if (T <= 4000.0f)
            x = -0.2661239e9f * invT3 - 0.2343589e6f * invT2 + 0.8776956e3f * invT + 0.179910f;
        else
            x = -3.0258469e9f * invT3 + 2.1070379e6f * invT2 + 0.2226347e3f * invT + 0.240390f;

        float x2 = x * x;
        float x3 = x2 * x;
        float y;
        if (T <= 2222.0f)
            y = -1.1063814f * x3 - 1.34811020f * x2 + 2.18555832f * x - 0.20219683f;
        else if (T <= 4000.0f)
            y = -0.9549476f * x3 - 1.37418593f * x2 + 2.09137015f * x - 0.16748867f;
        else
            y =  3.0817580f * x3 - 5.87338670f * x2 + 3.75112997f * x - 0.37001483f;

        float denom = max(-2.0f * x + 12.0f * y + 3.0f, 1.0e-6f);
        return float2(4.0f * x / denom, 6.0f * y / denom);
    }

    float3 UV60ToUnitYXYZ(float2 uv)
    {
        float denom = max(2.0f * uv.x - 8.0f * uv.y + 4.0f, 1.0e-6f);
        float x = (3.0f * uv.x) / denom;
        float y = max((2.0f * uv.y) / denom, 1.0e-4f);
        return float3(x / y, 1.0f, max(1.0f - x - y, 1.0e-4f) / y);
    }

    float3 ApplyExposureAndWhiteBalance(float3 xyzNits)
    {
        if (ExposureEV != 0.0f)
            xyzNits *= exp2(ExposureEV);

        [branch]
        if (abs(TemperatureK - 6500.0f) > 1.0e-3f || abs(TintDuv) > 1.0e-6f)
        {
            float T = clamp(TemperatureK, 2000.0f, 25000.0f);
            float2 uv0 = PlanckianUV60(T);
            float2 tang = normalize(PlanckianUV60(T + 2.0f) - PlanckianUV60(T - 2.0f));
            // Orthogonal isotemperature normal pointing strictly toward +v (above locus = green source)
            float2 norm = float2(tang.y, -tang.x);
            // Anchored at exact D65 for (6500 K, Duv = 0)
            float3 srcWhite = UV60ToUnitYXYZ(uv0 + UV60_D65_OFF + TintDuv * norm);

            float3x3 mCAT;
            float3x3 mCATInv;
            if (ChromaticAdaptation == 1)
            {
                mCAT    = M_BRADFORD;
                mCATInv = M_BRADFORD_INV;
            }
            else
            {
                mCAT    = M_CAT16;
                mCATInv = M_CAT16_INV;
            }

            float3 lmsD65 = mul(mCAT, D65_XYZ);
            float3 lmsSrc = max(mul(mCAT, srcWhite), float3(1.0e-5f, 1.0e-5f, 1.0e-5f));
            float3 gains  = lmsD65 / lmsSrc;
            xyzNits = mul(mCATInv, mul(mCAT, xyzNits) * gains);
        }
        return xyzNits;
    }

    // ---------------------------------------------------------------------------------------------
    // Stage 3: Wide-Gamut Working Log Space (DWG + DaVinci Intermediate OR ACEScg + ACEScct)
    //          + ACES 1.3 Reference Gamut Compression + Photometric Contrast & 5-Zone HDR Wheels
    // ---------------------------------------------------------------------------------------------

    // Exact Academy ACES 1.3 Reference Gamut Compression (S-2021-002) in linear AP1
    float3 ApplyACES13RGC_AP1(float3 rgb)
    {
        float ach = max(rgb.r, max(rgb.g, rgb.b));
        float3 outRgb = rgb;
        if (ach > 1.0e-6f)
        {
            float3 dist = (ach - rgb) / ach;
            float3 dComp = dist;
            if (dist.r > RGC_THR.r)
            {
                float dr = (dist.r - RGC_THR.r) / RGC_SCL.r;
                dComp.r = RGC_THR.r + RGC_SCL.r * (dr / SafePow(1.0f + SafePow(dr, RGC_PWR), RGC_INV_PWR));
            }
            if (dist.g > RGC_THR.g)
            {
                float dg = (dist.g - RGC_THR.g) / RGC_SCL.g;
                dComp.g = RGC_THR.g + RGC_SCL.g * (dg / SafePow(1.0f + SafePow(dg, RGC_PWR), RGC_INV_PWR));
            }
            if (dist.b > RGC_THR.b)
            {
                float db = (dist.b - RGC_THR.b) / RGC_SCL.b;
                dComp.b = RGC_THR.b + RGC_SCL.b * (db / SafePow(1.0f + SafePow(db, RGC_PWR), RGC_INV_PWR));
            }
            outRgb = ach - dComp * ach;
        }
        return outRgb;
    }

    float EncodeWorkingLogChannel(float x)
    {
        float res;
        if (WorkingLogSpace == 1)
            res = (x <= ACCT_LIN_CUT) ? (ACCT_A * x + ACCT_B) : ((log2(max(x, 1.0e-12f)) + 9.72f) / 17.52f);
        else
            res = (x <= DI_LIN_CUT) ? (x * DI_M) : ((log2(max(x + DI_A, 1.0e-12f)) + DI_B) * DI_C);
        return res;
    }

    float DecodeWorkingLogChannel(float v)
    {
        float res;
        if (WorkingLogSpace == 1)
            res = (v <= ACCT_LOG_CUT) ? ((v - ACCT_B) / ACCT_A) : exp2(clamp(v * 17.52f - 9.72f, -30.0f, 18.0f));
        else
            res = (v <= DI_LOG_CUT) ? (v / DI_M) : (exp2(clamp((v / DI_C) - DI_B, -30.0f, 18.0f)) - DI_A);
        return res;
    }

    float3 EncodeWorkingLog3(float3 c)
    {
        return float3(EncodeWorkingLogChannel(c.r), EncodeWorkingLogChannel(c.g), EncodeWorkingLogChannel(c.b));
    }

    float3 DecodeWorkingLog3(float3 c)
    {
        return float3(DecodeWorkingLogChannel(c.r), DecodeWorkingLogChannel(c.g), DecodeWorkingLogChannel(c.b));
    }

    // Smooth C-infinity contrast + shadow toe + highlight shoulder + black floor lift in log space
    float ApplyLogToneCurveChannel(float v, float logPivot, float logBlack, float wBlk)
    {
        float d = v - logPivot;
        // Smooth asymptotic toe (d < 0) and shoulder (d > 0) preserving exact value & slope at pivot
        float shaped = d * Contrast;
        if (d < 0.0f && ShadowToe != 0.0f)
        {
            float ad = -shaped;
            // Positive ShadowToe pulls deep shadows gently steeper/darker; negative opens shadows softly
            float k = ShadowToe * 2.2f;
            float factor = (k >= 0.0f) ? (1.0f + k * (ad / (ad + 0.22f))) : (1.0f / (1.0f + (-k) * (ad / (ad + 0.22f))));
            shaped = -ad * factor;
        }
        else if (d > 0.0f && HighlightShoulder != 0.0f)
        {
            float k = HighlightShoulder * 2.2f;
            float factor = (k >= 0.0f) ? (1.0f / (1.0f + k * (shaped / (shaped + 0.28f)))) : (1.0f + (-k) * (shaped / (shaped + 0.28f)));
            shaped = shaped * factor;
        }
        float outV = logPivot + shaped;
        if (BlackLift != 0.0f)
        {
            // Soft black offset gated to deep shadows, keeping monotonicity above logBlack
            outV += BlackLift * 0.25f * wBlk;
            if (BlackLift < 0.0f)
                outV = max(outV, logBlack - 0.05f);
        }
        return outV;
    }

    float3 ApplyWorkingSpaceTonalGrading(float3 xyzNits, float refNits)
    {
        [branch]
        if (EnableACES13RGC)
        {
            float3 ap1 = mul(M_XYZ_TO_AP1, xyzNits);
            xyzNits = mul(M_AP1_TO_XYZ, ApplyACES13RGC_AP1(ap1));
        }

        bool hasLogCurve = (Contrast != 1.0f) || (ShadowToe != 0.0f) || (HighlightShoulder != 0.0f) || (BlackLift != 0.0f);
        bool hasZones    = (ZoneBlacksEV != 0.0f) || (ZoneShadowsEV != 0.0f) || (ZoneMidtonesEV != 0.0f) || (ZoneHighlightsEV != 0.0f) || (ZoneSpecularsEV != 0.0f);
        float3 xyzOut = xyzNits;
        [branch]
        if (hasLogCurve || hasZones)
        {
            float3x3 mToWork;
            float3x3 mFromWork;
            if (WorkingLogSpace == 1)
            {
                mToWork   = M_XYZ_TO_AP1;
                mFromWork = M_AP1_TO_XYZ;
            }
            else
            {
                mToWork   = M_XYZ_TO_DWG;
                mFromWork = M_DWG_TO_XYZ;
            }

            // Normalize linear working RGB so 1.0 = Reference Paper White and 0.18 = 18% Middle Gray
            float3 rgbLin = mul(mToWork, xyzNits) / refNits;
            float yRel = max(xyzNits.y / refNits, 0.0f);
            float ev = log2(max(yRel / 0.18f, 1.0e-5f));

            // 1. Photometric Log S-Curve Contrast, Toe, Shoulder & Black Floor
            if (hasLogCurve)
            {
                float logPivot = EncodeWorkingLogChannel(0.18f * exp2(ContrastPivotEV));
                float logBlack = EncodeWorkingLogChannel(0.0f);
                float wBlk = SmootherStep((0.0f - ev) / 4.5f);

                float3 vLog = EncodeWorkingLog3(rgbLin);
                vLog = float3(
                    ApplyLogToneCurveChannel(vLog.r, logPivot, logBlack, wBlk),
                    ApplyLogToneCurveChannel(vLog.g, logPivot, logBlack, wBlk),
                    ApplyLogToneCurveChannel(vLog.b, logPivot, logBlack, wBlk)
                );
                rgbLin = DecodeWorkingLog3(vLog);
            }

            // 2. DaVinci-Style 5-Zone HDR Exposure Wheels (smooth C-infinity EV-stop masks, chromaticity-invariant!)
            if (hasZones)
            {
                // Re-evaluate EV after log curve so zone masks track the live tonal placement cleanly
                float3 xyzCur = mul(mFromWork, rgbLin * refNits);
                float evCur = log2(max((xyzCur.y / refNits) / 0.18f, 1.0e-5f));

                float dShd = (evCur + 2.2f) / 1.5f;
                float dMid = (evCur - 0.0f) / 1.6f;
                float dHi  = (evCur - 2.2f) / 1.5f;

                float wBlkZone = SmootherStep((-2.0f - evCur) / 3.5f);
                float wShd = exp(-0.5f * min(dShd * dShd, 80.0f));
                float wMid = exp(-0.5f * min(dMid * dMid, 80.0f));
                float wHi  = exp(-0.5f * min(dHi  * dHi,  80.0f));
                float wSpc = SmootherStep((evCur - 2.0f) / 3.5f);

                float dEV = ZoneBlacksEV * wBlkZone + ZoneShadowsEV * wShd + ZoneMidtonesEV * wMid + ZoneHighlightsEV * wHi + ZoneSpecularsEV * wSpc;
                rgbLin *= exp2(clamp(dEV, -6.0f, 6.0f));
            }

            xyzOut = mul(mFromWork, rgbLin * refNits);
        }

        return xyzOut;
    }

    // ---------------------------------------------------------------------------------------------
    // Perceptual Appearance Transforms:
    //   Mode 0: Simplified Hellwig 2022 / CAM16-UCS (J', a, b) with configurable c1
    //   Mode 1: Exact Safdar et al. (2017) JzAzBz (Jz, az, bz)
    // ---------------------------------------------------------------------------------------------

    void GetCamAdaptParams(float refNits, out float fl, out float aw)
    {
        float k = 1.0f / (refNits + 1.0f);
        float k2 = k * k;
        float k4 = k2 * k2;
        float omk4 = 1.0f - k4;
        fl = 0.2f * k4 * refNits + 0.1f * (omk4 * omk4) * SafePow(refNits, 1.0f / 3.0f);
        float flp = SafePow(fl, CAM_POW);
        aw = flp / (CAM_SEMI + flp);
    }

    float GetCamMaxSafeJp()
    {
        float c1 = clamp(CAM16_UCS_Compression, 0.0f, 0.70f);
        float asymp = (c1 > 1.0e-4f) ? (((1.0f + c1) / c1) * 0.985f) : 16.0f;
        return min(asymp, 16.0f);
    }

    float CamNLForwardChannel(float lmsNits, float flOverRef)
    {
        float v = lmsNits * flOverRef;
        float vp = SafePow(abs(v), CAM_POW);
        float res = vp / (CAM_SEMI + vp);
        return (v < 0.0f) ? -res : res;
    }

    float CamNLInverseChannel(float ra, float refOverFl, bool clampPos)
    {
        float r = clampPos ? clamp(ra, 0.0f, 0.9995f) : clamp(ra, -0.9995f, 0.9995f);
        float ar = abs(r);
        float u = (CAM_SEMI * ar) / max(1.0f - ar, 1.0e-6f);
        float v = refOverFl * SafePow(u, CAM_INV_POW);
        return (r < 0.0f) ? -v : v;
    }

    float3 CamNLForward3(float3 lmsNits, float flOverRef)
    {
        return float3(
            CamNLForwardChannel(lmsNits.x, flOverRef),
            CamNLForwardChannel(lmsNits.y, flOverRef),
            CamNLForwardChannel(lmsNits.z, flOverRef)
        );
    }

    float3 CamNLInverse3(float3 ra, float refOverFl, bool clampPos)
    {
        return float3(
            CamNLInverseChannel(ra.x, refOverFl, clampPos),
            CamNLInverseChannel(ra.y, refOverFl, clampPos),
            CamNLInverseChannel(ra.z, refOverFl, clampPos)
        );
    }

    float CamAToJp(float A, float aw)
    {
        float c1 = clamp(CAM16_UCS_Compression, 0.0f, 0.70f);
        float J = SafePow(abs(A) / max(aw, 1.0e-12f), CAM_CZ);
        float Jp = ((1.0f + c1) * J) / (1.0f + c1 * J);
        return (A < 0.0f) ? -Jp : Jp;
    }

    float CamJpToA(float Jp, float aw)
    {
        float c1 = clamp(CAM16_UCS_Compression, 0.0f, 0.70f);
        float aJ = min(abs(Jp), GetCamMaxSafeJp());
        float J = aJ / max((1.0f + c1) - c1 * aJ, 1.0e-5f);
        float A = aw * SafePow(J, CAM_INV_CZ);
        return (Jp < 0.0f) ? -A : A;
    }

    float SignedJzPQForwardChannel(float lmsNits)
    {
        float clamped = clamp(lmsNits, -10000.0f, 10000.0f);
        float res;
        if (clamped >= 0.0f)
        {
            res = StabilizedPQForwardChannel(clamped, JZ_P, JZ_LMSP_ZERO);
        }
        else
        {
            float ax = -clamped;
            float x = SafePow(ax * 1.0e-4f, PQ_M1);
            float w = (PQ_K_NB * x) / (1.0f + PQ_C3 * x);
            if (w < 0.05f)
            {
                float w2 = w * w;
                float ln1p = w - 0.5f * w2 + (1.0f / 3.0f) * w2 * w - 0.25f * w2 * w2 + 0.2f * w2 * w2 * w;
                float a = JZ_P * ln1p;
                if (a < 0.05f)
                {
                    float a2 = a * a;
                    float em1 = a + 0.5f * a2 + (1.0f / 6.0f) * a2 * a + (1.0f / 24.0f) * a2 * a2;
                    res = JZ_LMSP_ZERO * (1.0f - em1);
                }
                else
                {
                    res = JZ_LMSP_ZERO * (2.0f - exp(a));
                }
            }
            else
            {
                res = (2.0f * JZ_LMSP_ZERO) - StabilizedPQForwardChannel(ax, JZ_P, JZ_LMSP_ZERO);
            }
        }
        return res;
    }

    float SignedJzPQInverseChannel(float lmspVal)
    {
        float res;
        if (lmspVal >= JZ_LMSP_ZERO)
            res = StabilizedPQInverseChannel(lmspVal, JZ_INV_P, JZ_LMSP_ZERO);
        else
            res = -StabilizedPQInverseChannel((2.0f * JZ_LMSP_ZERO) - lmspVal, JZ_INV_P, JZ_LMSP_ZERO);
        return res;
    }

    float3 SignedJzPQForward3(float3 v)
    {
        return float3(SignedJzPQForwardChannel(v.x), SignedJzPQForwardChannel(v.y), SignedJzPQForwardChannel(v.z));
    }

    float3 SignedJzPQInverse3(float3 v)
    {
        return float3(SignedJzPQInverseChannel(v.x), SignedJzPQInverseChannel(v.y), SignedJzPQInverseChannel(v.z));
    }

    // Unified Perceptual Forward / Inverse (switches seamlessly between CAM16-UCS and JzAzBz)
    float3 XYZNitsToPerceptual(float3 xyzNits, float refNits, float fl, float aw)
    {
        float3 outLab;
        if (PerceptualSpace == 1)
        {
            float3 lms  = mul(M_JZ_XYZ_TO_LMS, xyzNits);
            float3 lmsp = SignedJzPQForward3(lms);
            float3 izab = mul(M_JZ_LMSP_TO_IZAB, lmsp);
            float Iz = clamp(izab.x, -1.0f, 1.0f);
            float Jz = ((JZ_ONE_P_D * Iz) / (1.0f + JZ_D * Iz)) - JZ_D0;
            outLab = float3(clamp(Jz, -0.28f, 1.0f - JZ_D0), izab.y, izab.z);
        }
        else
        {
            float3 lms = mul(M_XYZ_TO_CAT16N, xyzNits);
            float3 ra  = CamNLForward3(lms, fl / refNits);
            float3 aab = mul(M_RA_TO_AAB, ra);
            outLab = float3(CamAToJp(aab.x, aw), aab.y, aab.z);
        }
        return outLab;
    }

    float PerceptualLToAchromatic(float L, float aw, bool clampPos)
    {
        float res;
        if (PerceptualSpace == 1)
        {
            float minJ = clampPos ? 0.0f : -0.28f;
            float Jzd  = clamp(L, minJ, 1.0f - JZ_D0) + JZ_D0;
            float minI = clampPos ? JZ_LMSP_ZERO : -1.0f;
            res = clamp(Jzd / max(JZ_ONE_P_D - JZ_D * Jzd, 1.0e-20f), minI, 1.0f);
        }
        else
        {
            float maxS = GetCamMaxSafeJp();
            float jp = clampPos ? clamp(L, 0.0f, maxS) : clamp(L, -maxS, maxS);
            res = CamJpToA(jp, aw);
        }
        return res;
    }

    float LuminanceNitsToPerceptualL(float nits, float refNits, float fl, float aw)
    {
        float res;
        if (PerceptualSpace == 1)
        {
            float2 lm = JZ_D65_LM * max(nits, 0.0f);
            float Iz = 0.5f * (StabilizedPQForwardChannel(lm.x, JZ_P, JZ_LMSP_ZERO) + StabilizedPQForwardChannel(lm.y, JZ_P, JZ_LMSP_ZERO));
            res = max(((JZ_ONE_P_D * Iz) / (1.0f + JZ_D * Iz)) - JZ_D0, 0.0f);
        }
        else
        {
            float A = CamNLForwardChannel(max(nits, 0.0f), fl / refNits);
            res = max(CamAToJp(A, aw), 0.0f);
        }
        return res;
    }

    float PerceptualLToLuminanceNits(float L, float refNits, float fl, float aw)
    {
        float res;
        if (PerceptualSpace == 1)
        {
            float Iz = PerceptualLToAchromatic(L, aw, true);
            res = StabilizedPQInverseChannel(Iz, JZ_INV_P, JZ_LMSP_ZERO) / JZ_D65_LMAVG;
        }
        else
        {
            float A = CamJpToA(max(L, 0.0f), aw);
            res = CamNLInverseChannel(A, refNits / fl, true);
        }
        return res;
    }

    float3 PerceptualToXYZNits(float3 lab, float refNits, float fl, float aw, bool clampToCone)
    {
        float3 xyz;
        if (PerceptualSpace == 1)
        {
            float Iz = PerceptualLToAchromatic(lab.x, aw, clampToCone);
            float3 cVec = mul(M_JZ_IZAB_TO_LMSP, float3(0.0f, lab.y, lab.z));
            float3 lmsp = Iz + cVec;
            float3 lms;
            if (clampToCone)
            {
                if (min(lmsp.x, min(lmsp.y, lmsp.z)) < JZ_LMSP_ZERO || max(lmsp.x, max(lmsp.y, lmsp.z)) > 1.0f)
                {
                    float loA = max(Iz - JZ_LMSP_ZERO, 0.0f);
                    float hiA = max(1.0f - Iz, 0.0f);
                    float sc = 1.0f;
                    if (cVec.x < 0.0f) sc = min(sc, loA / (-cVec.x));
                    if (cVec.y < 0.0f) sc = min(sc, loA / (-cVec.y));
                    if (cVec.z < 0.0f) sc = min(sc, loA / (-cVec.z));
                    if (cVec.x > 0.0f) sc = min(sc, hiA / ( cVec.x));
                    if (cVec.y > 0.0f) sc = min(sc, hiA / ( cVec.y));
                    if (cVec.z > 0.0f) sc = min(sc, hiA / ( cVec.z));
                    lmsp = clamp(Iz + cVec * saturate(sc), JZ_LMSP_ZERO, 1.0f);
                }
                lms = StabilizedPQInverse3(lmsp, JZ_INV_P, JZ_LMSP_ZERO);
            }
            else
            {
                lms = SignedJzPQInverse3(clamp(lmsp, -1.0f, 1.0f));
            }
            xyz = mul(M_JZ_LMS_TO_XYZ, lms);
        }
        else
        {
            float A = PerceptualLToAchromatic(lab.x, aw, clampToCone);
            float3 cVec = mul(M_AAB_TO_RA, float3(0.0f, lab.y, lab.z));
            float3 ra = A + cVec;
            float3 lms;
            if (clampToCone)
            {
                if (min(ra.x, min(ra.y, ra.z)) < 0.0f || max(ra.x, max(ra.y, ra.z)) > 0.9995f)
                {
                    float loA = max(A, 0.0f);
                    float hiA = max(0.9995f - A, 0.0f);
                    float sc = 1.0f;
                    if (cVec.x < 0.0f) sc = min(sc, loA / (-cVec.x));
                    if (cVec.y < 0.0f) sc = min(sc, loA / (-cVec.y));
                    if (cVec.z < 0.0f) sc = min(sc, loA / (-cVec.z));
                    if (cVec.x > 0.0f) sc = min(sc, hiA / ( cVec.x));
                    if (cVec.y > 0.0f) sc = min(sc, hiA / ( cVec.y));
                    if (cVec.z > 0.0f) sc = min(sc, hiA / ( cVec.z));
                    ra = clamp(A + cVec * saturate(sc), 0.0f, 0.9995f);
                }
                lms = CamNLInverse3(ra, refNits / fl, true);
            }
            else
            {
                lms = CamNLInverse3(clamp(ra, -0.9995f, 0.9995f), refNits / fl, false);
            }
            xyz = mul(M_CAT16N_TO_XYZ, lms);
        }
        return xyz;
    }

    // ---------------------------------------------------------------------------------------------
    // Stage 4: Perceptual Appearance Sculpting
    //          (Colorfulness, Skin-Protected Vibrance, Hellwig 2022 H-K Film Density,
    //           6-Vector C2 Color Slice, Constant-Luminance Split Toning, Highlight Path-to-White)
    // ---------------------------------------------------------------------------------------------

    // Exact Hellwig, Stolitzka & Fairchild (2022) Fourier hue-dependency function for H-K brightness
    float HellwigHKHueDep(float hueRad)
    {
        return -0.160f * cos(hueRad) + 0.132f * cos(2.0f * hueRad)
               - 0.405f * sin(hueRad) + 0.080f * sin(2.0f * hueRad) + 0.792f;
    }

    // Periodic C2 partition-of-unity interpolation across the 6 ordered perceptual hue anchors
    void Eval6VectorSlice(float hueDeg, out float dHueDeg, out float dChroma, out float dDensity)
    {
        float hAnch[6];
        if (PerceptualSpace == 1)
        {
            hAnch[0] = HUE_JZAZBZ[0]; hAnch[1] = HUE_JZAZBZ[1]; hAnch[2] = HUE_JZAZBZ[2];
            hAnch[3] = HUE_JZAZBZ[3]; hAnch[4] = HUE_JZAZBZ[4]; hAnch[5] = HUE_JZAZBZ[5];
        }
        else
        {
            hAnch[0] = HUE_CAM16[0]; hAnch[1] = HUE_CAM16[1]; hAnch[2] = HUE_CAM16[2];
            hAnch[3] = HUE_CAM16[3]; hAnch[4] = HUE_CAM16[4]; hAnch[5] = HUE_CAM16[5];
        }

        float vHue[6] = { SliceRedHue, SliceYelHue, SliceGrnHue, SliceCynHue, SliceBluHue, SliceMagHue };
        float vChr[6] = { SliceRedChroma, SliceYelChroma, SliceGrnChroma, SliceCynChroma, SliceBluChroma, SliceMagChroma };
        float vDen[6] = { SliceRedDensity, SliceYelDensity, SliceGrnDensity, SliceCynDensity, SliceBluDensity, SliceMagDensity };

        // Locate segment [k0, k1] wrapping seamlessly across 360 -> 0
        int k0 = 5;
        int k1 = 0;
        float span = (hAnch[0] + 360.0f) - hAnch[5];
        float rel  = (hueDeg >= hAnch[5]) ? (hueDeg - hAnch[5]) : (hueDeg + 360.0f - hAnch[5]);

        if (hueDeg >= hAnch[0] && hueDeg < hAnch[1])      { k0 = 0; k1 = 1; span = hAnch[1] - hAnch[0]; rel = hueDeg - hAnch[0]; }
        else if (hueDeg >= hAnch[1] && hueDeg < hAnch[2]) { k0 = 1; k1 = 2; span = hAnch[2] - hAnch[1]; rel = hueDeg - hAnch[1]; }
        else if (hueDeg >= hAnch[2] && hueDeg < hAnch[3]) { k0 = 2; k1 = 3; span = hAnch[3] - hAnch[2]; rel = hueDeg - hAnch[2]; }
        else if (hueDeg >= hAnch[3] && hueDeg < hAnch[4]) { k0 = 3; k1 = 4; span = hAnch[4] - hAnch[3]; rel = hueDeg - hAnch[3]; }
        else if (hueDeg >= hAnch[4] && hueDeg < hAnch[5]) { k0 = 4; k1 = 5; span = hAnch[5] - hAnch[4]; rel = hueDeg - hAnch[4]; }

        float w1 = SmootherStep(rel / max(span, 1.0f));
        float w0 = 1.0f - w1;
        dHueDeg  = w0 * vHue[k0] + w1 * vHue[k1];
        dChroma  = w0 * vChr[k0] + w1 * vChr[k1];
        dDensity = w0 * vDen[k0] + w1 * vDen[k1];
    }

    float ShortestHueDistDeg(float a, float b)
    {
        float d = abs(a - b);
        return min(d, 360.0f - d);
    }

    // Stage 5 Helper: Perceptual HDR Peak Tone Mapping (applied to lightness L only -> zero hue shift!)
    float ApplyPerceptualToneMapping(float L, float refNits, float fl, float aw, out float outToneRoll)
    {
        outToneRoll = 0.0f;
        float resL = L;
        [branch]
        if (ToneMappingMode != 0 && L > 0.0f)
        {
            float yNits = PerceptualLToLuminanceNits(L, refNits, fl, aw);
            float yTarget = max(TargetDisplayPeakNits, 80.0f);
            float yOut = yNits;

            if (ToneMappingMode == 1)
            {
                // Exact ITU-R BT.2390 Cubic Hermite EETF in normalized ST 2084 PQ perceptual intensity
                float ySource = max(SourcePeakNits, yTarget + 1.0f);
                float pqSrcMax = StabilizedPQForwardChannel(ySource, PQ_M2, PQ_ZERO_FLOOR);
                float pqTgtMax = StabilizedPQForwardChannel(yTarget, PQ_M2, PQ_ZERO_FLOOR);
                float maxLum = clamp(pqTgtMax / max(pqSrcMax, 1.0e-6f), 0.05f, 1.0f);
                float KS = 1.5f * maxLum - 0.5f;

                float pqIn = StabilizedPQForwardChannel(yNits, PQ_M2, PQ_ZERO_FLOOR);
                float e1 = saturate(pqIn / max(pqSrcMax, 1.0e-6f));
                float e2 = e1;
                if (e1 >= KS)
                {
                    float T = saturate((e1 - KS) / max(1.0f - KS, 1.0e-6f));
                    float T2 = T * T;
                    float T3 = T2 * T;
                    e2 = (2.0f * T3 - 3.0f * T2 + 1.0f) * KS
                       + (T3 - 2.0f * T2 + T) * (1.0f - KS)
                       + (-2.0f * T3 + 3.0f * T2) * maxLum;
                    outToneRoll = T;
                }
                yOut = StabilizedPQInverseChannel(e2 * pqSrcMax, PQ_INV_M2, PQ_ZERO_FLOOR);
            }
            else if (ToneMappingMode == 2)
            {
                // ACES 2.0-style Michaelis-Menten rational perceptual tone scale pinned strictly at 18% gray
                float yMid = 0.18f * refNits;
                float m = max(yTarget / yMid, 1.25f);
                float x = max(yNits / yMid, 0.0f);
                float gamma = (m / (m - 1.0f)) * clamp(ToneMapMidSlope, 0.80f, 1.35f);
                float xg = SafePow(x, gamma);
                float f = (m * xg) / (xg + (m - 1.0f));
                yOut = f * yMid;
                outToneRoll = saturate((yNits - refNits) / max(yTarget * 2.0f, 100.0f));
            }
            else
            {
                // C-Infinity Anchored Shoulder (flat-join roll-off pinned strictly <= 18% middle gray)
                // Leaves shadows & lower midtones 100% mathematically untouched while asymptotically
                // approaching TargetDisplayPeakNits with infinite-order smoothness and 0.00 deg hue error.
                float yAnchor = min(0.18f * refNits, yTarget * 0.5f);
                float shoulderRange = max(yTarget - yAnchor, 1.0e-4f);
                float d = max(yNits - yAnchor, 0.0f);
                if (d > 1.0e-6f)
                {
                    float comp = max(CInfinityShoulderStrength, 1.0f);
                    float invPos = min(shoulderRange / max(comp * d, 1.0e-12f), 80.0f);
                    float flatWeight = exp2(-invPos);
                    yOut = yAnchor + shoulderRange * (d / max(d * flatWeight + shoulderRange, 1.0e-12f));
                    outToneRoll = saturate(1.0f - (yOut / max(yNits, 1.0e-6f)));
                }
            }

            resL = LuminanceNitsToPerceptualL(yOut, refNits, fl, aw);
        }
        return resL;
    }

    float3 ApplyPerceptualSculptingAndToneMap(float3 lab, float refNits, float fl, float aw)
    {
        float LOrig = lab.x;
        float2 ab   = lab.yz;

        // Reference white lightness & chroma scale (identical behavioral feel across CAM16-UCS & JzAzBz!)
        float LRef = (PerceptualSpace == 1) ? LuminanceNitsToPerceptualL(refNits, refNits, fl, aw) : 1.0f;
        float cRef = (PerceptualSpace == 1) ? (0.44f * PerceptualLToAchromatic(LRef, aw, true)) : (1.50f * aw);

        float C = length(ab);
        float cNorm = C / max(cRef, 1.0e-6f);
        float hueRad = (C > 1.0e-9f) ? atan2(ab.y, ab.x) : 0.0f;
        float hueDeg = hueRad * (180.0f / PI);
        if (hueDeg < 0.0f) hueDeg += 360.0f;

        // Skin-tone protection mask (smooth Gaussian around verified skin hue center)
        float skinCenter = (PerceptualSpace == 1) ? 60.2f : 51.2f;
        float skinDist = ShortestHueDistDeg(hueDeg, skinCenter) / 24.0f;
        float skinMask = exp(-0.5f * min(skinDist * skinDist, 40.0f)) * SkinToneProtection;

        // 1. 6-Vector Perceptual Color Slice (C2 partition-of-unity, zero seam at 0/360)
        float dSliceHue, dSliceChroma, dSliceDensity;
        Eval6VectorSlice(hueDeg, dSliceHue, dSliceChroma, dSliceDensity);

        // Smooth chroma-gated weight so achromatic grays (C -> 0) never pick up hue/density noise
        float chromaGate = SmootherStep(cNorm / 0.12f);

        // Rotate hue smoothly
        if (abs(dSliceHue) > 1.0e-4f && C > 1.0e-9f)
        {
            float rot = dSliceHue * DEG_TO_RAD * chromaGate;
            float cr = cos(rot);
            float sr = sin(rot);
            ab = float2(ab.x * cr - ab.y * sr, ab.x * sr + ab.y * cr);
            hueRad = atan2(ab.y, ab.x);
        }

        // 2. Perceptual Colorfulness, Chroma-Weighted Vibrance, and Slice Chroma
        float chromaMult = 1.0f;
        if (Colorfulness != 1.0f)
        {
            float effColor = (Colorfulness > 1.0f) ? lerp(Colorfulness, 1.0f, skinMask * 0.65f) : Colorfulness;
            chromaMult *= effColor;
        }
        if (Vibrance != 0.0f)
        {
            // Boosts low/mid chroma smoothly while tapering off cleanly for already-saturated colors
            float satDamp = 1.0f / (1.0f + 1.8f * cNorm * cNorm);
            float vibMask = (Vibrance > 0.0f) ? (satDamp * (1.0f - skinMask * 0.75f)) : satDamp;
            chromaMult *= max(1.0f + Vibrance * vibMask, 0.0f);
        }
        if (dSliceChroma != 0.0f)
        {
            chromaMult *= max(1.0f + dSliceChroma * chromaGate, 0.0f);
        }
        ab *= chromaMult;

        // Recompute normalized chroma after chroma adjustments for accurate H-K density
        float cNormNew = length(ab) / max(cRef, 1.0e-6f);

        // 3. Hellwig 2022 Helmholtz-Kohlrausch Subtractive Film Density & 6-Vector Slice Density
        float LNew = LOrig;
        if (SubtractiveFilmDensity != 0.0f && cNormNew > 1.0e-6f)
        {
            // Map JzAzBz hue angle gently to CAM16 reference if JzAzBz is active so H_dep aligns cleanly
            float hkHueRad = (PerceptualSpace == 1) ? (hueRad - 10.0f * DEG_TO_RAD) : hueRad;
            float hDep = HellwigHKHueDep(hkHueRad);
            // Exact Hellwig 2022 C^0.587 power law scaled smoothly to lightness range (positive = deeper!)
            float hkWeight = hDep * SafePow(min(cNormNew, 2.5f), 0.587f);
            LNew *= max(1.0f - SubtractiveFilmDensity * 0.24f * hkWeight, 0.20f);
        }
        if (dSliceDensity != 0.0f && cNormNew > 1.0e-6f)
        {
            float sliceWeight = SafePow(min(cNormNew, 2.0f), 0.70f) * chromaGate;
            LNew *= max(1.0f - dSliceDensity * 0.35f * sliceWeight, 0.25f);
        }

        // 4. Constant-Luminance Perceptual Split Toning (Shadows / Highlights in opponent (a, b))
        if ((SplitShadowStrength > 0.0f || SplitHighlightStrength > 0.0f) && LNew > 1.0e-5f)
        {
            float yCur = PerceptualLToLuminanceNits(LNew, refNits, fl, aw);
            float evSplit = log2(max(yCur / (0.18f * refNits), 1.0e-5f)) - SplitBalanceEV;
            // Smooth black-protecting shadow weight (0 at pure black so blacks stay cleanly neutral!)
            float blackProtect = SmootherStep((LNew / max(LRef, 1.0e-4f)) / 0.14f);
            float wHi  = SmootherStep((evSplit + 1.5f) / 3.0f);
            float wShd = (1.0f - wHi) * blackProtect;

            float shRad = SplitShadowHue * DEG_TO_RAD;
            float hiRad = SplitHighlightHue * DEG_TO_RAD;
            float2 tintVec = (SplitShadowStrength * wShd) * float2(cos(shRad), sin(shRad))
                           + (SplitHighlightStrength * wHi) * float2(cos(hiRad), sin(hiRad));
            ab += tintVec * (cRef * 0.55f);
        }

        // 5. Optional Perceptual HDR Peak Tone Mapping (J'-only -> zero hue skew!)
        float toneRoll;
        LNew = ApplyPerceptualToneMapping(LNew, refNits, fl, aw, toneRoll);

        // 6. Scale opponent chroma proportionally with achromatic-cone ratio when lightness changed
        if (ChromaPreservation > 0.0f && LOrig > 1.0e-7f && LNew >= 0.0f && abs(LNew - LOrig) > 1.0e-7f)
        {
            float aOrig = PerceptualLToAchromatic(LOrig, aw, true);
            float aNew  = PerceptualLToAchromatic(LNew,  aw, true);
            float ratio = (aOrig > 1.0e-12f) ? clamp(aNew / aOrig, 0.0f, 3.0f) : 1.0f;
            float cScale = max(1.0f + ChromaPreservation * (ratio - 1.0f), 0.0f);
            ab *= cScale;
        }

        // 7. ACES 2.0-Style Highlight Path-to-White Chroma Roll-Off (exact manual control: 0.0 = off)
        if (HighlightDesaturation > 0.0f && LNew > 0.0f)
        {
            float yFinal = PerceptualLToLuminanceNits(LNew, refNits, fl, aw);
            float hiExcess = max(yFinal / refNits - 0.85f, 0.0f);
            float hiWeight = max(hiExcess / (hiExcess + 2.5f), (ToneMappingMode != 0) ? toneRoll : 0.0f);
            float roll = 1.0f - saturate(HighlightDesaturation * hiWeight * 0.90f);
            ab *= roll;
        }

        return float3(LNew, ab.x, ab.y);
    }

    // ---------------------------------------------------------------------------------------------
    // Stage 6: Volumetric 12-Iteration Adaptive Constant-(J', h) Soft-Knee Gamut Mapping
    // ---------------------------------------------------------------------------------------------

    bool EvalScaledChromaToTargetRGB(
        float AVal, float3 chromaVec, float s, float3x3 matLMSToTarget, float maxNits,
        float refOverFl, bool useRelTol, out float3 outRgb)
    {
        outRgb = float3(0.0f, 0.0f, 0.0f);
        bool ok = false;
        [branch]
        if (PerceptualSpace == 1)
        {
            float3 lmsp = AVal + s * chromaVec;
            float coneTol = useRelTol ? (1.0e-6f * max(AVal, JZ_LMSP_ZERO)) : 0.0f;
            bool inCone = (min(lmsp.x, min(lmsp.y, lmsp.z)) >= (JZ_LMSP_ZERO - coneTol))
                       && (max(lmsp.x, max(lmsp.y, lmsp.z)) <= (1.0f + coneTol));
            if (inCone)
            {
                float3 lms = StabilizedPQInverse3(clamp(lmsp, JZ_LMSP_ZERO, 1.0f), JZ_INV_P, JZ_LMSP_ZERO);
                outRgb = mul(matLMSToTarget, lms);
                float peakCh = max(outRgb.r, max(outRgb.g, outRgb.b));
                float chTol = useRelTol ? (2.0e-4f * max(peakCh, 1.0e-3f)) : 0.0f;
                ok = (min(outRgb.r, min(outRgb.g, outRgb.b)) >= -chTol)
                  && (max(outRgb.r, max(outRgb.g, outRgb.b)) <= (maxNits + chTol));
            }
        }
        else
        {
            float3 ra = AVal + s * chromaVec;
            float coneTol = useRelTol ? (1.0e-6f * max(AVal, 1.0e-6f)) : 0.0f;
            bool inCone = (min(ra.x, min(ra.y, ra.z)) >= -coneTol)
                       && (max(ra.x, max(ra.y, ra.z)) <= (0.9995f + coneTol));
            if (inCone)
            {
                float3 lms = CamNLInverse3(clamp(ra, 0.0f, 0.9995f), refOverFl, true);
                outRgb = mul(matLMSToTarget, lms);
                float peakCh = max(outRgb.r, max(outRgb.g, outRgb.b));
                float chTol = useRelTol ? (2.0e-4f * max(peakCh, 1.0e-3f)) : 0.0f;
                ok = (min(outRgb.r, min(outRgb.g, outRgb.b)) >= -chTol)
                  && (max(outRgb.r, max(outRgb.g, outRgb.b)) <= (maxNits + chTol));
            }
        }
        return ok;
    }

    float3 GamutMapPerceptualToTargetRGB(
        float3 lab, float3x3 matLMSToTarget, float maxNits,
        float refNits, float fl, float aw, bool softRollOff)
    {
        float refOverFl = refNits / fl;
        float AVal = PerceptualLToAchromatic(lab.x, aw, true);
        float3 chromaVec;
        if (PerceptualSpace == 1)
            chromaVec = mul(M_JZ_IZAB_TO_LMSP, float3(0.0f, lab.y, lab.z));
        else
            chromaVec = mul(M_AAB_TO_RA, float3(0.0f, lab.y, lab.z));

        float3 rgb0;
        bool ok0 = EvalScaledChromaToTargetRGB(AVal, chromaVec, 0.0f, matLMSToTarget, maxNits, refOverFl, true, rgb0);
        float3 finalRgb = clamp(rgb0, 0.0f, maxNits);

        float maxChroma = max(abs(chromaVec.x), max(abs(chromaVec.y), abs(chromaVec.z)));
        if (ok0 && maxChroma >= 1.0e-12f)
        {
            if (softRollOff)
            {
                float knee = clamp(GamutSoftKnee, 0.30f, 0.98f);
                float invKnee = 1.0f / knee;

                float3 rgbKnee;
                if (EvalScaledChromaToTargetRGB(AVal, chromaVec, invKnee, matLMSToTarget, maxNits, refOverFl, false, rgbKnee))
                {
                    float3 rgb1;
                    EvalScaledChromaToTargetRGB(AVal, chromaVec, 1.0f, matLMSToTarget, maxNits, refOverFl, true, rgb1);
                    finalRgb = clamp(rgb1, 0.0f, maxNits);
                }
                else
                {
                    float3 rgb1;
                    bool ok1 = EvalScaledChromaToTargetRGB(AVal, chromaVec, 1.0f, matLMSToTarget, maxNits, refOverFl, true, rgb1);
                    float lo = ok1 ? 1.0f : 0.0f;
                    float hi = ok1 ? invKnee : 1.0f;
                    float3 rgbTmp;
                    [loop]
                    for (int iter = 0; iter < 12; ++iter)
                    {
                        float mid = 0.5f * (lo + hi);
                        if (EvalScaledChromaToTargetRGB(AVal, chromaVec, mid, matLMSToTarget, maxNits, refOverFl, false, rgbTmp))
                            lo = mid;
                        else
                            hi = mid;
                    }
                    float sEdge = lo;
                    float rho = 1.0f / max(sEdge, 1.0e-6f);
                    float excess = max(rho - knee, 0.0f);
                    float margin = max(1.0f - knee, 1.0e-6f);
                    float rhoOut = knee + margin * (excess / (margin + excess));
                    float sFinal = min(rhoOut * sEdge, 1.0f);

                    float3 rgbMapped;
                    EvalScaledChromaToTargetRGB(AVal, chromaVec, sFinal, matLMSToTarget, maxNits, refOverFl, false, rgbMapped);
                    finalRgb = clamp(rgbMapped, 0.0f, maxNits);
                }
            }
            else
            {
                float3 rgb1;
                if (EvalScaledChromaToTargetRGB(AVal, chromaVec, 1.0f, matLMSToTarget, maxNits, refOverFl, true, rgb1))
                {
                    finalRgb = clamp(rgb1, 0.0f, maxNits);
                }
                else
                {
                    float lo = 0.0f;
                    float hi = 1.0f;
                    [loop]
                    for (int iter = 0; iter < 12; ++iter)
                    {
                        float mid = 0.5f * (lo + hi);
                        float3 rgbMid;
                        if (EvalScaledChromaToTargetRGB(AVal, chromaVec, mid, matLMSToTarget, maxNits, refOverFl, false, rgbMid))
                            lo = mid;
                        else
                            hi = mid;
                    }
                    float3 rgbMapped;
                    EvalScaledChromaToTargetRGB(AVal, chromaVec, lo, matLMSToTarget, maxNits, refOverFl, false, rgbMapped);
                    finalRgb = clamp(rgbMapped, 0.0f, maxNits);
                }
            }
        }
        return finalRgb;
    }

    float3 GamutProtectLinearRGB(float3 rgb, float3 lumaWeights, float maxVal)
    {
        float Y = dot(rgb, lumaWeights);
        float3 res;
        if (Y <= 0.0f)
        {
            res = float3(0.0f, 0.0f, 0.0f);
        }
        else if (Y >= maxVal)
        {
            res = float3(maxVal, maxVal, maxVal);
        }
        else
        {
            float minC = min(rgb.r, min(rgb.g, rgb.b));
            if (minC < 0.0f)
            {
                float t = Y / max(Y - minC, 1.0e-20f);
                rgb = lerp(float3(Y, Y, Y), rgb, saturate(t));
            }
            float maxC = max(rgb.r, max(rgb.g, rgb.b));
            if (maxC > maxVal)
            {
                float t = (maxVal - Y) / max(maxC - Y, 1.0e-20f);
                rgb = lerp(float3(Y, Y, Y), rgb, saturate(t));
            }
            res = clamp(rgb, 0.0f, maxVal);
        }
        return res;
    }

    // Preserves 100% of physically valid Rec.709 / P3 / Rec.2020 / ACES AP0 colors (unrestricted nits)
    // untouched while preventing negative luminance (Y < 0) or imaginary out-of-AP0 pixels on scRGB.
    float3 GuardPhysicalAP0XYZ(float3 xyzNits)
    {
        float Y = xyzNits.y;
        float3 res = float3(0.0f, 0.0f, 0.0f);
        if (Y > 0.0f)
        {
            float3 ap0 = mul(M_XYZ_TO_AP0, xyzNits);
            float minC = min(ap0.r, min(ap0.g, ap0.b));
            if (minC < 0.0f)
            {
                float t = saturate((Y / max(Y - minC, 1.0e-20f)) * 0.999f);
                res = lerp(D65_XYZ * Y, xyzNits, t);
            }
            else
            {
                res = xyzNits;
            }
        }
        return res;
    }

    bool EvalScaledChromaToPhysicalAP0XYZ(
        float AVal, float3 chromaVec, float s, float refOverFl, float margin, out float3 outXyz)
    {
        outXyz = float3(0.0f, 0.0f, 0.0f);
        bool ok = false;
        [branch]
        if (PerceptualSpace == 1)
        {
            float3 lmsp = AVal + s * chromaVec;
            if (max(abs(lmsp.x), max(abs(lmsp.y), abs(lmsp.z))) <= 1.0f)
            {
                float3 lms = SignedJzPQInverse3(lmsp);
                outXyz = mul(M_JZ_LMS_TO_XYZ, lms);
                float3 rgb709 = mul(M_XYZ_TO_REC709, outXyz);
                float maxAbs = max(abs(rgb709.r), max(abs(rgb709.g), abs(rgb709.b)));
                if (outXyz.y >= margin * max(maxAbs, 1.0e-6f))
                {
                    float3 ap0 = mul(M_XYZ_TO_AP0, outXyz);
                    ok = (min(ap0.r, min(ap0.g, ap0.b)) >= margin * max(outXyz.y, 1.0e-6f));
                }
            }
        }
        else
        {
            float3 ra = AVal + s * chromaVec;
            if (max(abs(ra.x), max(abs(ra.y), abs(ra.z))) <= 0.9995f)
            {
                float3 lms = CamNLInverse3(ra, refOverFl, false);
                outXyz = mul(M_CAT16N_TO_XYZ, lms);
                float3 rgb709 = mul(M_XYZ_TO_REC709, outXyz);
                float maxAbs = max(abs(rgb709.r), max(abs(rgb709.g), abs(rgb709.b)));
                if (outXyz.y >= margin * max(maxAbs, 1.0e-6f))
                {
                    float3 ap0 = mul(M_XYZ_TO_AP0, outXyz);
                    ok = (min(ap0.r, min(ap0.g, ap0.b)) >= margin * max(outXyz.y, 1.0e-6f));
                }
            }
        }
        return ok;
    }

    float3 MapPerceptualToPhysicalAP0XYZ(float3 lab, float refNits, float fl, float aw)
    {
        float3 res = float3(0.0f, 0.0f, 0.0f);
        if (lab.x > 0.0f)
        {
            float refOverFl = refNits / fl;
            float AVal = PerceptualLToAchromatic(lab.x, aw, true);
            float3 chromaVec;
            if (PerceptualSpace == 1)
                chromaVec = mul(M_JZ_IZAB_TO_LMSP, float3(0.0f, lab.y, lab.z));
            else
                chromaVec = mul(M_AAB_TO_RA, float3(0.0f, lab.y, lab.z));

            float3 xyz1;
            if (EvalScaledChromaToPhysicalAP0XYZ(AVal, chromaVec, 1.0f, refOverFl, 0.0f, xyz1))
            {
                res = xyz1;
            }
            else
            {
                float lo = 0.0f;
                float hi = 1.0f;
                float3 xyzTmp;
                [loop]
                for (int iter = 0; iter < 12; ++iter)
                {
                    float mid = 0.5f * (lo + hi);
                    if (EvalScaledChromaToPhysicalAP0XYZ(AVal, chromaVec, mid, refOverFl, 1.0e-3f, xyzTmp))
                        lo = mid;
                    else
                        hi = mid;
                }
                EvalScaledChromaToPhysicalAP0XYZ(AVal, chromaVec, lo, refOverFl, 0.0f, res);
                res = GuardPhysicalAP0XYZ(res);
            }
        }
        return res;
    }

    // ---------------------------------------------------------------------------------------------
    // Studio HDR Diagnostics (Zero ALU overhead when DiagnosticView == 0)
    // ---------------------------------------------------------------------------------------------

    float3 RenderDiagnosticView(float3 xyzNits, float3 labFinal, int cs, float refNits, float fl, float aw)
    {
        float3 visSrgb = float3(0.0f, 0.0f, 0.0f);
        float Y = xyzNits.y;

        if (DiagnosticView == 1)
        {
            // Dolby / SMPTE HDR False Color Nit Zones
            float mid18 = 0.18f * refNits;
            if (Y < 0.1f)               visSrgb = float3(0.28f, 0.05f, 0.45f); // Deep black crush (<0.1 nits)
            else if (Y < 5.0f)          visSrgb = float3(0.08f, 0.22f, 0.65f); // Deep shadow (<5 nits)
            else if (Y < mid18 * 0.85f) visSrgb = float3(0.05f, 0.58f, 0.72f); // Lower shadow
            else if (Y < mid18 * 1.18f) visSrgb = float3(0.15f, 0.78f, 0.25f); // Exact 18% middle gray band!
            else if (Y < 100.0f)
            {
                float g = lerp(0.30f, 0.65f, saturate((Y - mid18) / max(100.0f - mid18, 1.0f)));
                visSrgb = float3(g, g, g);                                     // Neutral midtone-to-SDR-white
            }
            else if (Y < 203.0f)        visSrgb = float3(0.95f, 0.88f, 0.15f); // 100..203 nits (SDR white -> HDR white)
            else if (Y < 400.0f)        visSrgb = float3(0.98f, 0.55f, 0.08f); // 203..400 nits
            else if (Y < 1000.0f)       visSrgb = float3(0.95f, 0.15f, 0.10f); // 400..1000 nits
            else if (Y < 4000.0f)       visSrgb = float3(0.95f, 0.15f, 0.85f); // 1000..4000 nits
            else                        visSrgb = float3(1.00f, 1.00f, 1.00f); // >4000 nits extreme specular
        }
        else if (DiagnosticView == 2)
        {
            // Wide-Gamut Excursion Heatmap: Gray=Rec.709, Cyan=P3-only, Yellow=Rec.2020-only, Red=>Rec.2020
            float3 r709  = mul(M_XYZ_TO_REC709,  xyzNits);
            float3 rP3   = mul(M_XYZ_TO_P3,      xyzNits);
            float3 r2020 = mul(M_XYZ_TO_REC2020, xyzNits);
            float tol = -1.0e-3f * max(Y, 1.0f);
            float lumGray = saturate(SafePow(max(Y / refNits, 0.0f), 0.45f) * 0.65f);
            if (min(r2020.r, min(r2020.g, r2020.b)) < tol)
                visSrgb = float3(1.00f, 0.10f, 0.15f); // Outside Rec.2020
            else if (min(rP3.r, min(rP3.g, rP3.b)) < tol)
                visSrgb = float3(1.00f, 0.85f, 0.08f); // Inside Rec.2020, outside Display P3
            else if (min(r709.r, min(r709.g, r709.b)) < tol)
                visSrgb = float3(0.08f, 0.85f, 0.95f); // Inside Display P3, outside Rec.709
            else
                visSrgb = float3(lumGray, lumGray, lumGray); // Inside Rec.709
        }
        else if (DiagnosticView == 3)
        {
            // Clipping Zebra: Blue = crushed black, Red = peak clipped
            float peakLim = (cs == 1) ? max(SDRWhiteNits, 1.0f) : ((ToneMappingMode != 0) ? TargetDisplayPeakNits : ((cs == 4) ? HLGPeakNits : 10000.0f));
            float3 checkRgb;
            if (cs == 1)
                checkRgb = mul(M_XYZ_TO_REC709, xyzNits);
            else
                checkRgb = mul(M_XYZ_TO_REC2020, xyzNits);
            float lumGray = saturate(SafePow(max(Y / refNits, 0.0f), 0.45f) * 0.70f);
            if (min(checkRgb.r, min(checkRgb.g, checkRgb.b)) <= 1.0e-5f && Y <= 1.0e-4f)
                visSrgb = float3(0.05f, 0.25f, 1.00f);
            else if (max(checkRgb.r, max(checkRgb.g, checkRgb.b)) >= peakLim * 0.995f)
                visSrgb = float3(1.00f, 0.08f, 0.08f);
            else
                visSrgb = float3(lumGray, lumGray, lumGray);
        }
        else
        {
            // Perceptual Chroma Map (brightness = normalized perceptual colorfulness C_norm)
            float LRef = (PerceptualSpace == 1) ? LuminanceNitsToPerceptualL(refNits, refNits, fl, aw) : 1.0f;
            float cRef = (PerceptualSpace == 1) ? (0.44f * PerceptualLToAchromatic(LRef, aw, true)) : (1.50f * aw);
            float cn = saturate(length(labFinal.yz) / max(cRef, 1.0e-6f));
            visSrgb = float3(cn, cn, cn);
        }

        // Encode diagnostic RGB cleanly at reference white luminance so it's readable in both SDR & HDR!
        float3 visNits709 = SDRToLinear(saturate(visSrgb)) * refNits;
        return XYZNitsToBackBuffer(mul(M_REC709_TO_XYZ, visNits709), cs);
    }

    // ---------------------------------------------------------------------------------------------
    // Neutral Bypass Check (Guarantees Exact 0.0 Bit-Identical Pass-Through When All Sliders = 0)
    // ---------------------------------------------------------------------------------------------

    bool IsGradeNeutral()
    {
        bool sliceZero = (SliceRedHue == 0.0f && SliceRedChroma == 0.0f && SliceRedDensity == 0.0f)
                      && (SliceYelHue == 0.0f && SliceYelChroma == 0.0f && SliceYelDensity == 0.0f)
                      && (SliceGrnHue == 0.0f && SliceGrnChroma == 0.0f && SliceGrnDensity == 0.0f)
                      && (SliceCynHue == 0.0f && SliceCynChroma == 0.0f && SliceCynDensity == 0.0f)
                      && (SliceBluHue == 0.0f && SliceBluChroma == 0.0f && SliceBluDensity == 0.0f)
                      && (SliceMagHue == 0.0f && SliceMagChroma == 0.0f && SliceMagDensity == 0.0f);

        return (MasterBlend <= 0.0f)
            || (!EnableACES13RGC
                && ExposureEV == 0.0f
                && abs(TemperatureK - 6500.0f) <= 1.0e-3f
                && abs(TintDuv) <= 1.0e-6f
                && Contrast == 1.0f
                && ShadowToe == 0.0f
                && HighlightShoulder == 0.0f
                && BlackLift == 0.0f
                && ZoneBlacksEV == 0.0f
                && ZoneShadowsEV == 0.0f
                && ZoneMidtonesEV == 0.0f
                && ZoneHighlightsEV == 0.0f
                && ZoneSpecularsEV == 0.0f
                && Colorfulness == 1.0f
                && Vibrance == 0.0f
                && SubtractiveFilmDensity == 0.0f
                && HighlightDesaturation == 0.0f
                && SplitShadowStrength == 0.0f
                && SplitHighlightStrength == 0.0f
                && ToneMappingMode == 0
                && TargetGamutOverride == 0
                && sliceZero);
    }

    // ---------------------------------------------------------------------------------------------
    // Main Single-Pass Full-Precision Pixel Shader
    // ---------------------------------------------------------------------------------------------

    void PostProcessVS(in uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD0)
    {
        uv.x = (id == 2) ? 2.0f : 0.0f;
        uv.y = (id == 1) ? 2.0f : 0.0f;
        pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    }

    float4 PS_PhysicalHDRGrade(float4 vpos : SV_Position, float2 uv : TEXCOORD0) : SV_Target
    {
        const int2 imgSize = int2(BUFFER_WIDTH, BUFFER_HEIGHT);
        int2 p = _PHDRG_PIXEL_COORD(vpos, uv, imgSize);
        float4 origPixel = _PHDRG_FETCH(SampBackBuffer, p, imgSize);

        if (SplitScreenCompare && (uv.x < SplitPosition))
        {
            if (abs(uv.x - SplitPosition) < (BUFFER_RCP_WIDTH * 1.5f))
                return float4(0.5f, 0.5f, 0.5f, origPixel.a);
            return origPixel;
        }

        [branch]
        if (IsGradeNeutral() && DiagnosticView == 0)
            return origPixel;

        int cs = GetActiveColorSpace();
        float refNits = GetReferenceWhiteNits(cs);
        float fl, aw;
        GetCamAdaptParams(refNits, fl, aw);

        // Stage 1: Exact Display EOTF -> Physical CIE XYZ (in nits)
        float3 xyzOrig = BackBufferToXYZNits(origPixel.rgb, cs);

        // Stage 2: Physical Optics (EV Exposure) + Physiological White Balance (Planckian/Duv + CAT16/Bradford)
        float3 xyz = ApplyExposureAndWhiteBalance(xyzOrig);

        // Stage 3: Wide-Gamut Working Log Space (DWG/DI or ACEScg/ACEScct) + RGC + Contrast + 5-Zone HDR
        xyz = ApplyWorkingSpaceTonalGrading(xyz, refNits);

        // Stage 4 & 5: Perceptual Appearance Sculpting (CAM16-UCS / JzAzBz) + Optional Perceptual HDR Tone Map
        float3 labOrig  = XYZNitsToPerceptual(xyzOrig, refNits, fl, aw);
        float3 labPre   = XYZNitsToPerceptual(xyz,     refNits, fl, aw);
        float3 labFinal = ApplyPerceptualSculptingAndToneMap(labPre, refNits, fl, aw);

        // Master Blend in perceptual appearance space (smooth perceptual crossfade!)
        if (MasterBlend < 1.0f)
            labFinal = lerp(labOrig, labFinal, saturate(MasterBlend));

        // Diagnostic Views (evaluated on graded physical XYZ before gamut clamp so excursions are visible!)
        [branch]
        if (DiagnosticView != 0)
        {
            float3 xyzDiag = PerceptualToXYZNits(labFinal, refNits, fl, aw, false);
            return float4(RenderDiagnosticView(xyzDiag, labFinal, cs, refNits, fl, aw), origPixel.a);
        }

        // Stage 6: Resolve Target Limiting Gamut & Execute 12-Iteration Adaptive Gamut Mapping
        int limGamut = (TargetGamutOverride > 0) ? TargetGamutOverride : ((cs == 1) ? 1 : 3);
        float maxNits = (cs == 1) ? max(SDRWhiteNits, 1.0f) : ((cs == 4) ? max(HLGPeakNits, 100.0f) : 10000.0f);
        if (ToneMappingMode != 0)
            maxNits = min(maxNits, max(TargetDisplayPeakNits, 80.0f));

        float3x3 matXYZToTarget;
        float3x3 matTargetToXYZ;
        float3   lumaTarget;
        if (limGamut == 1)
        {
            matXYZToTarget = M_XYZ_TO_REC709;
            matTargetToXYZ = M_REC709_TO_XYZ;
            lumaTarget     = LUMA_REC709;
        }
        else if (limGamut == 2)
        {
            matXYZToTarget = M_XYZ_TO_P3;
            matTargetToXYZ = M_P3_TO_XYZ;
            lumaTarget     = LUMA_P3;
        }
        else
        {
            matXYZToTarget = M_XYZ_TO_REC2020;
            matTargetToXYZ = M_REC2020_TO_XYZ;
            lumaTarget     = LUMA_REC2020;
        }

        float3 xyzFinal;
        if (GamutMappingMode == 0 || GamutMappingMode == 1)
        {
            float3x3 matLMSToXYZ;
            if (PerceptualSpace == 1)
                matLMSToXYZ = M_JZ_LMS_TO_XYZ;
            else
                matLMSToXYZ = M_CAT16N_TO_XYZ;
            float3x3 matLMSToTarget = mul(matXYZToTarget, matLMSToXYZ);
            float3 targetRgb = GamutMapPerceptualToTargetRGB(
                labFinal, matLMSToTarget, maxNits, refNits, fl, aw, GamutMappingMode == 0);
            xyzFinal = mul(matTargetToXYZ, targetRgb);
        }
        else if (GamutMappingMode == 2)
        {
            float3 xyzRaw = PerceptualToXYZNits(labFinal, refNits, fl, aw, true);
            float3 targetRgb = GamutProtectLinearRGB(mul(matXYZToTarget, xyzRaw), lumaTarget, maxNits);
            xyzFinal = mul(matTargetToXYZ, targetRgb);
        }
        else
        {
            if (cs == 2)
            {
                xyzFinal = MapPerceptualToPhysicalAP0XYZ(labFinal, refNits, fl, aw);
            }
            else
            {
                xyzFinal = PerceptualToXYZNits(labFinal, refNits, fl, aw, true);
                float3 targetRgb = clamp(mul(matXYZToTarget, xyzFinal), 0.0f, maxNits);
                xyzFinal = mul(matTargetToXYZ, targetRgb);
            }
        }

        float3 rgbOut = XYZNitsToBackBuffer(xyzFinal, cs);

    #if defined(BUFFER_COLOR_BIT_DEPTH) && ((BUFFER_COLOR_BIT_DEPTH == 8) || (BUFFER_COLOR_BIT_DEPTH == 10))
        if (EnableOutputDithering && (cs != 2) && max(rgbOut.r, max(rgbOut.g, rgbOut.b)) > 0.0f)
        {
        #if BUFFER_COLOR_BIT_DEPTH == 10
            const float lsb = 1.0f / 1023.0f;
        #else
            const float lsb = 1.0f / 255.0f;
        #endif
            rgbOut = saturate(rgbOut + TPDFNoise(float2(p)) * lsb);
        }
    #endif

        return float4(rgbOut, origPixel.a);
    }

    // ---------------------------------------------------------------------------------------------
    // Technique Definition
    // ---------------------------------------------------------------------------------------------

    technique PhysicalHDR_ColorGrade <
        ui_label = "Physical HDR Color Grader (DWG / CAT16 / Hellwig CAM16-UCS)";
        ui_tooltip = "Maximum-precision single-pass 32-bit float HDR/SDR color grading pipeline combining:\n"
                     "  - Exact CIE CAT16 / Bradford Planckian CCT + orthogonal Duv white balance\n"
                     "  - DaVinci Wide Gamut + Intermediate (or ACEScg + ACEScct) photometric log & 5-zone HDR wheels\n"
                     "  - Hellwig 2022 / CAM16-UCS (or JzAzBz) perceptual colorfulness, H-K film density & 6-vector Color Slice\n"
                     "  - ITU-R BT.2390 Hermite EETF / ACES 2.0 Michaelis-Menten tone mapping & 12-iter volumetric gamut map.";
    >
    {
        pass Grade
        {
            VertexShader = PostProcessVS;
            PixelShader  = PS_PhysicalHDRGrade;
            SRGBWriteEnable = false;
        }
    }
}
