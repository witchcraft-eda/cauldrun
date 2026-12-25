//! Live Apple Silicon Metal 100k-dispatch `@autoreleasepool` soak test and 60-digit exact
//! decimal oracle verifying every real and complex `DS_FLOAT2_MSL_HEADER` operation.

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, SharedMetalArena,
};

type F64Pair = (f64, f64);
type ComplexPair = (F64Pair, F64Pair);

struct RealCase {
    label: &'static str,
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    add: F64Pair,
    sub: F64Pair,
    mul: Option<F64Pair>,
    div: F64Pair,
    sqrt: Option<F64Pair>,
    fma: Option<F64Pair>,
    exp: Option<F64Pair>,
    log: Option<F64Pair>,
    sin: Option<F64Pair>,
    cos: Option<F64Pair>,
}

struct ComplexCase {
    label: &'static str,
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    theta: [f32; 2],
    add: ComplexPair,
    sub: ComplexPair,
    mul: Option<ComplexPair>,
    div: ComplexPair,
    conj: ComplexPair,
    abs: F64Pair,
    fma: Option<ComplexPair>,
    exp_i: ComplexPair,
}

// Reference outputs generated at 110-digit precision via Python `decimal` on the exact
// `[hi, lo]` float2 inputs and split into lossless 106-bit `(ref_hi, ref_lo)` f64 pairs.
const REAL_ORACLE: &[RealCase] = &[
    RealCase {
        // 60-digit exact refs: add=5.859874482048844868131709517911076545715332031250000000000000e+0
        //                      div=1.155727349790921719603826678285535382197152241484686384126317e+0
        label: "normal_irrational",
        a: [f32::from_bits(0x40490fdb), f32::from_bits(0xb3bbbd2e)],
        b: [f32::from_bits(0x402df854), f32::from_bits(0x33b14577)],
        c: [f32::from_bits(0x3fb504f3), f32::from_bits(0x32cfe77a)],
        add: (5.859874482048845, 0.0),
        sub: (0.42331082513074847, 0.0),
        mul: Some((8.539734222673586, 1.9530202665828765e-16)),
        div: (1.1557273497909217, -1.2305239105553206e-17),
        sqrt: Some((1.772453850905517, 2.811092374850525e-18)),
        fma: Some((9.953947785046681, 1.9530202665828765e-16)),
        exp: Some((23.14069263277935, -1.3023790569616394e-16)),
        log: Some((1.1447298858494013, -8.074905045059364e-18)),
        sin: Some((-3.4302489988857658e-15, 1.6956855320738471e-31)),
        cos: Some((-1.0, 5.883304097178399e-30)),
    },
    RealCase {
        // 60-digit exact refs: add=1.192092895507812500000000000000000000000000000000000000000000e-7
        //                      div=-1.000000119209289550781250000000000000000000000000000000000000e+0
        label: "cancellation_near_zero",
        a: [f32::from_bits(0x3f800001), f32::from_bits(0x00000000)],
        b: [f32::from_bits(0xbf800000), f32::from_bits(0x00000000)],
        c: [f32::from_bits(0x2b8cbccc), f32::from_bits(0x1d96f509)],
        add: (1.1920928955078125e-07, 0.0),
        sub: (2.0000001192092896, 0.0),
        mul: Some((-1.0000001192092896, 0.0)),
        div: (-1.0000001192092896, 0.0),
        sqrt: Some((1.000000059604643, 1.0587911051817915e-22)),
        fma: Some((-1.0000001192082895, -8.890058234082978e-17)),
        exp: Some((2.71828215250351, -1.0232122346990231e-17)),
        log: Some((1.1920928244535446e-07, -4.411680420709267e-24)),
        sin: Some((0.8414710492169446, -4.705988491330598e-17)),
        cos: Some((0.5403022055569776, -8.75757118277946e-18)),
    },
    RealCase {
        // 60-digit exact refs: add=9.996373456789006013423204421997070312500000000000000000000000e+3
        //                      div=-2.666699588477068270246187845865885416666666666666666666666667e+3
        label: "large_trig_10k",
        a: [f32::from_bits(0x461c407e), f32::from_bits(0x39d6e9ba)],
        b: [f32::from_bits(0xc0700000), f32::from_bits(0x00000000)],
        c: [f32::from_bits(0x3e000000), f32::from_bits(0x00000000)],
        add: (9996.373456789006, 0.0),
        sub: (10003.873456789006, 0.0),
        mul: Some((-37500.46296295877, 0.0)),
        div: (-2666.699588477068, -1.5158245029548803e-13),
        sqrt: Some((100.00061728203984, 4.022504495946995e-15)),
        fma: Some((-37500.33796295877, 0.0)),
        exp: None,
        log: Some((9.210352717578877, -5.648089777317065e-16)),
        sin: Some((-0.42053998650056285, -9.17373754931315e-18)),
        cos: Some((-0.9072740047825169, -1.895904883015078e-19)),
    },
    RealCase {
        // 60-digit exact refs: add=-9.999987512345678987912833690643310546875000000000000000000000e+4
        //                      div=-2.000007502469135797582566738128662109375000000000000000000000e+5
        label: "large_trig_neg100k",
        a: [f32::from_bits(0xc7c35030), f32::from_bits(0xb901742e)],
        b: [f32::from_bits(0x3f000000), f32::from_bits(0x00000000)],
        c: [f32::from_bits(0x47435030), f32::from_bits(0x3881742e)],
        add: (-99999.87512345679, 0.0),
        sub: (-100000.87512345679, 0.0),
        mul: Some((-50000.187561728395, 0.0)),
        div: (-200000.75024691358, 0.0),
        sqrt: None,
        fma: Some((0.0, 0.0)),
        exp: None,
        log: None,
        sin: Some((0.33289029946037635, -2.553381783749329e-17)),
        cos: Some((-0.9429655606251911, -1.075614840802663e-17)),
    },
    RealCase {
        // 60-digit exact refs: add=4.391591653589792088041576789692044258117675781250000000000000e+0
        //                      div=2.513273322871833670433261431753635406494140625000000000000000e+0
        label: "near_pi_cancellation",
        a: [f32::from_bits(0x40490fd6), f32::from_bits(0x33e0c701)],
        b: [f32::from_bits(0x3fa00000), f32::from_bits(0x00000000)],
        c: [f32::from_bits(0xc07b53ce), f32::from_bits(0x330a47ed)],
        add: (4.391591653589792, 0.0),
        sub: (1.891591653589792, 0.0),
        mul: Some((3.92698956698724, 0.0)),
        div: (2.5132733228718336, 8.881784197001253e-17),
        sqrt: Some((1.7724535688107015, -4.749362315349983e-18)),
        fma: Some((-4.3301275987062127e-07, 0.0)),
        exp: Some((23.14066949209818, 3.1677104289685496e-17)),
        log: Some((1.1447295675394629, 9.688311039201139e-17)),
        sin: Some((1.0000000011502544e-06, 8.191128548699274e-24)),
        cos: Some((-0.9999999999995, -4.444914079110522e-17)),
    },
    RealCase {
        // 60-digit exact refs: add=3.499999999999999735739272983814363016108472947962582111358643e-6
        //                      div=4.000000000000000169406589450860082654280679267309480606023940e-1
        label: "small_positive",
        a: [f32::from_bits(0x358637bd), f32::from_bits(0x2735ed8d)],
        b: [f32::from_bits(0x3627c5ac), f32::from_bits(0x298e368f)],
        c: [f32::from_bits(0xabd31b32), f32::from_bits(0x9de26f8d)],
        add: (3.4999999999999995e-06, 2.117582368135751e-22),
        sub: (-1.4999999999999998e-06, 0.0),
        mul: Some((2.5e-12, -1.8088098248220577e-28)),
        div: (0.4, -5.263801547417122e-18),
        sqrt: Some((0.001, -4.344262579877856e-20)),
        fma: Some((9.999999999999996e-13, 2.1067409254373256e-29)),
        exp: Some((1.0000010000005, 3.798296823219851e-17)),
        log: Some((-13.815510557964274, -5.191549935450145e-16)),
        sin: Some((9.999999999998333e-07, -1.2934294374718995e-23)),
        cos: Some((0.9999999999995, 4.4450291212217726e-17)),
    },
    RealCase {
        // 60-digit exact refs: add=1.750000003725290298461914062500000000000000000000000000000000e+0
        //                      div=1.333333338300387064615885416666666666666666666666666666666667e+0
        label: "near_one_log",
        a: [f32::from_bits(0x3f800000), f32::from_bits(0x31800000)],
        b: [f32::from_bits(0x3f400000), f32::from_bits(0x00000000)],
        c: [f32::from_bits(0xbf400000), f32::from_bits(0x00000000)],
        add: (1.7500000037252903, 0.0),
        sub: (0.2500000037252903, 0.0),
        mul: Some((0.7500000027939677, 0.0)),
        div: (1.3333333383003871, -7.401486830834377e-17),
        sqrt: Some((1.0000000018626451, -1.7347234727456328e-18)),
        fma: Some((2.7939677238464355e-09, 0.0)),
        exp: Some((2.718281838585434, 2.685410485144933e-17)),
        log: Some((3.72529029152302e-09, 1.7232929380039827e-26)),
        sin: Some((0.8414709868206794, -6.094218871934666e-18)),
        cos: Some((0.5403023027334161, -4.466506707068417e-17)),
    },
    RealCase {
        // 60-digit exact refs: add=8.026249999999999999722444243843710864894092082977294921875000e+1
        //                      div=6.420000000000001425526363618701314434381281759670486582188111e+3
        label: "exp_upper_safe",
        a: [f32::from_bits(0x42a08000), f32::from_bits(0x00000000)],
        b: [f32::from_bits(0x3c4ccccd), f32::from_bits(0xaf4ccccd)],
        c: [f32::from_bits(0xbf800000), f32::from_bits(0x00000000)],
        add: (80.2625, -2.8449465006019636e-15),
        sub: (80.2375, 2.8449465006019636e-15),
        mul: Some((1.0031249999999998, -4.5102810375396984e-17)),
        div: (6420.000000000002, -3.934630399271552e-13),
        sqrt: Some((8.958236433584458, 1.676616234686472e-16)),
        fma: Some((0.0031249999999997773, 0.0)),
        exp: Some((7.114299965830304e+34, 1.0706496350855703e+18)),
        log: Some((4.385146762010125, 2.580689907221894e-16)),
        sin: Some((-0.9903013037606052, 1.0714871666238057e-17)),
        cos: Some((0.13893641628473632, 8.653374214900157e-18)),
    },
    RealCase {
        // 60-digit exact refs: exp=3.096083367386663814984455245600936571879027716827147165389667e-31
        // (-70.25 keeps the low f32 word strictly normal >= f32::MIN_POSITIVE = 1.175e-38)
        label: "exp_lower_safe",
        a: [f32::from_bits(0xc28c8000), f32::from_bits(0x00000000)],
        b: [f32::from_bits(0xbc4ccccd), f32::from_bits(0x2f4ccccd)],
        c: [f32::from_bits(0x3f800000), f32::from_bits(0x00000000)],
        add: (-70.2625, 2.8449465006019636e-15),
        sub: (-70.2375, -2.8449465006019636e-15),
        mul: Some((0.8781249999999998, -1.734723475976807e-17)),
        div: (5620.000000000001, 3.3839597790574797e-13),
        sqrt: None,
        fma: Some((1.8781249999999998, -1.734723475976807e-17)),
        exp: Some((3.0960833673866636e-31, 1.9078910188130807e-47)),
        log: None,
        sin: Some((-0.9065179727230256, -2.079863337606307e-17)),
        cos: Some((0.4221672241305995, -2.6351935463802796e-17)),
    },
    RealCase {
        // 60-digit exact refs: add=2.222222211222221397004430344192000000000000000000000000000000e+30
        //                      div=1.249999988609374256452763725873547962499239684663269064200162e+0
        label: "large_positive_1e30",
        a: [f32::from_bits(0x717951aa), f32::from_bits(0xe2b8baf8)],
        b: [f32::from_bits(0x71477488), f32::from_bits(0x63ceffdb)],
        c: [f32::from_bits(0x6fa18f08), f32::from_bits(0xe2a3251c)],
        add: (2.2222222112222214e+30, 0.0),
        sub: (2.469135690246906e+29, 0.0),
        mul: None,
        div: (1.2499999886093742, 3.238384844361385e-17),
        sqrt: Some((1111111106111110.8, -0.0035699915781942666)),
        fma: None,
        exp: None,
        log: Some((69.28827381213702, 1.4780251030143866e-15)),
        sin: None,
        cos: None,
    },
    RealCase {
        // 60-digit exact refs: add=3.734567890123456428447565297946665375906474194290013667261319e-25
        //                      div=4.938271560493824109845757816950210592736382002355201278117375e-1
        label: "near_boundary_1e_25",
        a: [f32::from_bits(0x1618d505), f32::from_bits(0x89b1f8a1)],
        b: [f32::from_bits(0x169abe15), f32::from_bits(0x89caee2b)],
        c: [f32::from_bits(0x961abe15), f32::from_bits(0x094aee2b)],
        add: (3.7345678901234564e-25, 0.0),
        sub: (-1.265432109876544e-25, 0.0),
        mul: None,
        div: (0.49382715604938243, -2.0939212990415107e-17),
        sqrt: Some((3.5136418288201434e-13, -6.976055795117424e-30)),
        fma: None,
        exp: Some((1.0, 1.2345678901234562e-25)),
        log: Some((-57.35390630253549, 1.9966561153933587e-15)),
        sin: Some((1.2345678901234562e-25, -3.136127287256092e-76)),
        cos: Some((1.0, -7.620789376619411e-51)),
    },
];

const COMPLEX_ORACLE: &[ComplexCase] = &[
    ComplexCase {
        // 60-digit exact refs: div.re=-1.830217034868132778785112187876956094068317350725878451515923e+0
        //                      div.im=-3.194334129087076441517767310314188847915797194822374068508853e-1
        //                      abs   =4.154354402313318106407010345173849282024582385808247320659583e+0
        label: "normal_pi_e",
        a: [
            f32::from_bits(0x40490fdb),
            f32::from_bits(0xb3bbbd2e),
            f32::from_bits(0xc02df854),
            f32::from_bits(0xb3b14577),
        ],
        b: [
            f32::from_bits(0xbfb504f3),
            f32::from_bits(0xb2cfe77a),
            f32::from_bits(0x3fddb3d7),
            f32::from_bits(0x330584cb),
        ],
        c: [
            f32::from_bits(0x3f13be5d),
            f32::from_bits(0xb1dab19c),
            f32::from_bits(0xbe9a9e20),
            f32::from_bits(0xb1d8d6c7),
        ],
        theta: [f32::from_bits(0x3f860a92), f32::from_bits(0xb2fa5193)],
        add: ((1.7273790912167009, 0.0), (-0.9862310208901697, 0.0)),
        sub: ((4.5558062159628925, 0.0), (-4.450332636027927, 0.0)),
        mul: Some((
            (0.2653192980239287, -9.54441063577431e-18),
            (9.285629120861786, -3.6097419935431346e-17),
        )),
        div: (
            (-1.8302170348681328, 2.9471179167187646e-17),
            (-0.31943341290870764, -7.328141419146846e-18),
        ),
        conj: ((3.1415926535897967, 0.0), (2.718281828459048, 0.0)),
        abs: (4.154354402313318, -2.1098979603320933e-16),
        fma: Some((
            (0.8424427548129408, 4.596674059548352e-17),
            (8.983641466540687, 4.0799178991463127e-16),
        )),
        exp_i: (
            (0.4999999999999995, 2.216281933653355e-17),
            (0.8660254037844389, -7.242793030926723e-18),
        ),
    },
    ComplexCase {
        // 60-digit exact refs: div.re=-1.000001000000001027956386678852140903472900390625000000000000e+0
        //                      div.im=0.000000000000000000000000000000000000000000000000000000000000e+12
        //                      abs   =1.414214976586658875646601095172696800648003352009831009865543e+0
        label: "cancellation_complex",
        a: [
            f32::from_bits(0x3f800008),
            f32::from_bits(0x3346f7a1),
            f32::from_bits(0xbf800008),
            f32::from_bits(0xb346f7a1),
        ],
        b: [
            f32::from_bits(0xbf800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
        ],
        c: [
            f32::from_bits(0x358637bd),
            f32::from_bits(0x2735ed8d),
            f32::from_bits(0xb58637bd),
            f32::from_bits(0xa735ed8d),
        ],
        theta: [f32::from_bits(0xc0e3f35c), f32::from_bits(0x34322e42)],
        add: (
            (1.0000000010279564e-06, 0.0),
            (-1.0000000010279564e-06, 0.0),
        ),
        sub: ((2.000001000000001, 0.0), (-2.000001000000001, 0.0)),
        mul: Some(((0.0, 0.0), (2.000002000000002, 0.0))),
        div: ((-1.000001000000001, 0.0), (0.0, 0.0)),
        conj: ((1.000001000000001, 0.0), (1.000001000000001, 0.0)),
        abs: (1.414214976586659, -8.049034264815866e-17),
        fma: Some(((1e-06, 0.0), (2.000001000000002, 1.3977801223061508e-16))),
        exp_i: (
            (0.6672606441680248, -4.5523169902440364e-17),
            (-0.7448242965589084, -1.1385255528330812e-17),
        ),
    },
    ComplexCase {
        // 60-digit exact refs: div.re=-5.599999999999993082470972358916905593802013426444183290574563e-1
        //                      div.im=-1.920000000000000201761263306198121704116750263891680111082524e+0
        //                      abs   =4.999999999999999367588184745574481129638414606691957257385287e+30
        label: "extreme_large_1e30",
        a: [
            f32::from_bits(0x72177617),
            f32::from_bits(0x65b3869b),
            f32::from_bits(0xf249f2ca),
            f32::from_bits(0x654bee63),
        ],
        b: [
            f32::from_bits(0x71977617),
            f32::from_bits(0x6533869b),
            f32::from_bits(0x71c9f2ca),
            f32::from_bits(0xe4cbee63),
        ],
        c: [
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ],
        theta: [f32::from_bits(0x461c4100), f32::from_bits(0x00000000)],
        add: (
            (4.5000000000000005e+30, 0.0),
            (-1.9999999999999995e+30, 0.0),
        ),
        sub: ((1.5000000000000002e+30, 0.0), (-5.999999999999998e+30, 0.0)),
        mul: None,
        div: (
            (-0.5599999999999993, -3.211250929149375e-17),
            (-1.9200000000000002, -5.077093195717683e-17),
        ),
        conj: ((3.0000000000000003e+30, 0.0), (3.999999999999999e+30, 0.0)),
        abs: (4.999999999999999e+30, 112589990684262.48),
        fma: None,
        exp_i: (
            (-0.8469449538885279, 3.99839987381503e-17),
            (-0.5316805855800637, -3.4942670860713377e-17),
        ),
    },
    ComplexCase {
        // 60-digit exact refs: div.re=0.000000000000000000000000000000000000000000000000000000000000e+60
        //                      div.im=-2.000000000000000000000000000000000000000000000000000000000000e+0
        //                      abs   =5.000000000000002006225397866286487334851910169209593825026346e-25
        label: "extreme_small_1e_25",
        a: [
            f32::from_bits(0x16b9b0e6),
            f32::from_bits(0x89f38434),
            f32::from_bits(0x16f79688),
            f32::from_bits(0x8a225822),
        ],
        b: [
            f32::from_bits(0x96779688),
            f32::from_bits(0x09a25822),
            f32::from_bits(0x1639b0e6),
            f32::from_bits(0x89738434),
        ],
        c: [
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ],
        theta: [f32::from_bits(0xc61c4300), f32::from_bits(0x00000000)],
        add: ((9.999999999999972e-26, 0.0), (5.500000000000003e-25, 0.0)),
        sub: ((5.0000000000000005e-25, 0.0), (2.500000000000004e-25, 0.0)),
        mul: None,
        div: ((0.0, 0.0), (-2.0, 1e-109)),
        conj: ((2.999999999999999e-25, 0.0), (-4.0000000000000034e-25, 0.0)),
        abs: (5.000000000000002e-25, -3.67341984631964e-41),
        fma: None,
        exp_i: (
            (-0.48836287130649775, 1.8005065301630122e-17),
            (0.8726406510868452, 3.0995681661442897e-17),
        ),
    },
    ComplexCase {
        // 60-digit exact refs: div.re=2.588190451025210613739860657130754081467089001818741233614094e-1
        //                      div.im=9.659258262890682127863207495218693599303219681731790539226697e-1
        //                      abs   =1.000000000000000539385824181751747498813002650677070288284398e+0
        label: "twiddle_fft_high_k",
        a: [
            f32::from_bits(0x3f3504f3),
            f32::from_bits(0x324fe77a),
            f32::from_bits(0x3f3504f3),
            f32::from_bits(0x324fe77a),
        ],
        b: [
            f32::from_bits(0x3f5db3d7),
            f32::from_bits(0x328584cb),
            f32::from_bits(0xbf000000),
            f32::from_bits(0x00000000),
        ],
        c: [
            f32::from_bits(0xbe000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3ec00000),
            f32::from_bits(0x00000000),
        ],
        theta: [f32::from_bits(0x40490f76), f32::from_bits(0x32d1a0be)],
        add: ((1.5731321849709872, 0.0), (0.2071067811865479, 0.0)),
        sub: ((-0.15891862259789136, 0.0), (1.207106781186548, 0.0)),
        mul: Some((
            (0.9659258262890692, 4.2912663738978287e-17),
            (0.25881904510252135, -1.259848749227954e-17),
        )),
        div: (
            (0.2588190451025211, -1.1169325154502325e-17),
            (0.9659258262890682, 1.159490844999967e-17),
        ),
        conj: ((0.7071067811865479, 0.0), (-0.7071067811865479, 0.0)),
        abs: (1.0000000000000004, 9.529661433168913e-17),
        fma: Some((
            (0.8409258262890692, 4.2912663738978287e-17),
            (0.6338190451025213, 4.2912663738978287e-17),
        )),
        exp_i: (
            (-0.9999999997127567, -4.709326776022992e-17),
            (2.3968449807613392e-05, -8.662901624103056e-22),
        ),
    },
];

/// Compute exact `|(got_hi + got_lo) - (ref_hi + ref_lo)|` without double-rounding loss.
fn ds_abs_err(got: [f32; 2], expected: F64Pair) -> f64 {
    let diff_hi = f64::from(got[0]) - expected.0;
    let diff_lo = f64::from(got[1]) - expected.1;
    (diff_hi + diff_lo).abs()
}

fn check_real_op(op: &str, label: &str, got: [f32; 2], expected: F64Pair, scale_floor: f64) {
    let err = ds_abs_err(got, expected);
    let denom = (expected.0 + expected.1).abs().max(scale_floor).max(1e-35);
    let rel = err / denom;
    assert!(
        rel < 1e-13,
        "oracle mismatch for {op} [{label}]: got={got:?}, expected={expected:?}, abs_err={err:.3e}, rel={rel:.3e}"
    );
}

fn check_complex_op(op: &str, label: &str, got: [f32; 4], expected: ComplexPair, scale_floor: f64) {
    let err_re = ds_abs_err([got[0], got[1]], expected.0);
    let err_im = ds_abs_err([got[2], got[3]], expected.1);
    let err = err_re.hypot(err_im);
    let mag = (expected.0.0 + expected.0.1)
        .hypot(expected.1.0 + expected.1.1)
        .max(scale_floor)
        .max(1e-35);
    let rel = err / mag;
    assert!(
        rel < 1e-13,
        "oracle mismatch for {op} [{label}]: got={got:?}, expected={expected:?}, abs_err={err:.3e}, rel={rel:.3e}"
    );
}

#[test]
fn ds_float2_and_complex_match_60_digit_exact_oracle_on_metal_gpu() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let mut msl = String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + 2048);
    msl.push_str("#include <metal_stdlib>\n");
    msl.push_str(DS_FLOAT2_MSL_HEADER);
    msl.push_str(
        r#"
kernel void oracle_real_eval(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device const float2* c [[buffer(2)]],
    device float2* out_add [[buffer(3)]],
    device float2* out_sub [[buffer(4)]],
    device float2* out_mul [[buffer(5)]],
    device float2* out_div [[buffer(6)]],
    device float2* out_sqrt [[buffer(7)]],
    device float2* out_fma [[buffer(8)]],
    device float2* out_exp [[buffer(9)]],
    device float2* out_log [[buffer(10)]],
    device float2* out_sin [[buffer(11)]],
    device float2* out_cos [[buffer(12)]],
    constant uint& n [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        float2 x = a[gid];
        float2 y = b[gid];
        float2 z = c[gid];
        out_add[gid] = ds_add(x, y);
        out_sub[gid] = ds_sub(x, y);
        out_mul[gid] = ds_mul(x, y);
        out_div[gid] = ds_div(x, y);
        out_sqrt[gid] = ds_sqrt(x);
        out_fma[gid] = ds_fma(x, y, z);
        out_exp[gid] = ds_exp(x);
        out_log[gid] = ds_log(x);
        ds_sincos_t sc = ds_sincos(x);
        out_sin[gid] = sc.s;
        out_cos[gid] = sc.c;
    }
}

kernel void oracle_complex_eval(
    device const ds_complex* a [[buffer(0)]],
    device const ds_complex* b [[buffer(1)]],
    device const ds_complex* c [[buffer(2)]],
    device const float2* theta [[buffer(3)]],
    device ds_complex* out_add [[buffer(4)]],
    device ds_complex* out_sub [[buffer(5)]],
    device ds_complex* out_mul [[buffer(6)]],
    device ds_complex* out_div [[buffer(7)]],
    device ds_complex* out_conj [[buffer(8)]],
    device float2* out_abs [[buffer(9)]],
    device ds_complex* out_fma [[buffer(10)]],
    device ds_complex* out_expi [[buffer(11)]],
    constant uint& n [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        ds_complex za = a[gid];
        ds_complex zb = b[gid];
        ds_complex zc = c[gid];
        out_add[gid] = dsc_add(za, zb);
        out_sub[gid] = dsc_sub(za, zb);
        out_mul[gid] = dsc_mul(za, zb);
        out_div[gid] = dsc_div(za, zb);
        out_conj[gid] = dsc_conj(za);
        out_abs[gid] = dsc_abs(za);
        out_fma[gid] = dsc_fma(za, zb, zc);
        out_expi[gid] = dsc_exp_i(theta[gid]);
    }
}
"#,
    );

    let pipes = ctx
        .compile_library_kernels_with_options(
            "cr10_oracle_60digit",
            &msl,
            &["oracle_real_eval", "oracle_complex_eval"],
            false,
        )
        .expect("compile oracle kernels");

    // 1. Evaluate all real oracle vectors on GPU.
    let nr = REAL_ORACLE.len();
    let nr_u32 = nr as u32;
    let mut ra = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let mut rb = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let mut rc = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_add = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_sub = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_mul = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_div = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_sqrt = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_fma = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_exp = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_log = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_sin = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();
    let r_cos = ctx.alloc_shared::<[f32; 2]>(nr).unwrap();

    for (i, case) in REAL_ORACLE.iter().enumerate() {
        ra.as_mut_slice::<[f32; 2]>(nr)[i] = case.a;
        rb.as_mut_slice::<[f32; 2]>(nr)[i] = case.b;
        rc.as_mut_slice::<[f32; 2]>(nr)[i] = case.c;
    }

    // SAFETY: All 13 buffers hold `nr` `float2` slots with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipes[0],
            &[
                MetalBufferBinding::new(0, &ra),
                MetalBufferBinding::new(1, &rb),
                MetalBufferBinding::new(2, &rc),
                MetalBufferBinding::new(3, &r_add),
                MetalBufferBinding::new(4, &r_sub),
                MetalBufferBinding::new(5, &r_mul),
                MetalBufferBinding::new(6, &r_div),
                MetalBufferBinding::new(7, &r_sqrt),
                MetalBufferBinding::new(8, &r_fma),
                MetalBufferBinding::new(9, &r_exp),
                MetalBufferBinding::new(10, &r_log),
                MetalBufferBinding::new(11, &r_sin),
                MetalBufferBinding::new(12, &r_cos),
            ],
            &[MetalBytesBinding::from_pod(13, &nr_u32)],
            nr,
            0,
        )
    }
    .expect("dispatch real oracle");

    for (i, case) in REAL_ORACLE.iter().enumerate() {
        let a_mag = (f64::from(case.a[0]) + f64::from(case.a[1])).abs();
        let b_mag = (f64::from(case.b[0]) + f64::from(case.b[1])).abs();
        let c_mag = (f64::from(case.c[0]) + f64::from(case.c[1])).abs();

        check_real_op(
            "ds_add",
            case.label,
            r_add.as_slice::<[f32; 2]>(nr)[i],
            case.add,
            0.0,
        );
        check_real_op(
            "ds_sub",
            case.label,
            r_sub.as_slice::<[f32; 2]>(nr)[i],
            case.sub,
            0.0,
        );
        check_real_op(
            "ds_div",
            case.label,
            r_div.as_slice::<[f32; 2]>(nr)[i],
            case.div,
            0.0,
        );

        if let Some(exp_mul) = case.mul {
            check_real_op(
                "ds_mul",
                case.label,
                r_mul.as_slice::<[f32; 2]>(nr)[i],
                exp_mul,
                0.0,
            );
        }
        if let Some(exp_sqrt) = case.sqrt {
            check_real_op(
                "ds_sqrt",
                case.label,
                r_sqrt.as_slice::<[f32; 2]>(nr)[i],
                exp_sqrt,
                0.0,
            );
        }
        if let Some(exp_fma) = case.fma {
            // For near-exact `a*b + c` cancellation, scale error by `|a*b| + |c|`.
            let fma_scale = a_mag * b_mag + c_mag;
            check_real_op(
                "ds_fma",
                case.label,
                r_fma.as_slice::<[f32; 2]>(nr)[i],
                exp_fma,
                fma_scale,
            );
        }
        if let Some(exp_v) = case.exp {
            check_real_op(
                "ds_exp",
                case.label,
                r_exp.as_slice::<[f32; 2]>(nr)[i],
                exp_v,
                0.0,
            );
        }
        if let Some(exp_log) = case.log {
            check_real_op(
                "ds_log",
                case.label,
                r_log.as_slice::<[f32; 2]>(nr)[i],
                exp_log,
                0.0,
            );
        }
        if let Some(exp_sin) = case.sin {
            // Unit-circle trig bound: `< 1e-13` relative to `max(|sin|, 1.0)` (or `|x|` for tiny x).
            let trig_scale = a_mag.min(1.0);
            check_real_op(
                "ds_sin",
                case.label,
                r_sin.as_slice::<[f32; 2]>(nr)[i],
                exp_sin,
                trig_scale,
            );
        }
        if let Some(exp_cos) = case.cos {
            check_real_op(
                "ds_cos",
                case.label,
                r_cos.as_slice::<[f32; 2]>(nr)[i],
                exp_cos,
                1.0,
            );
        }
    }

    // 2. Evaluate all complex oracle vectors on GPU.
    let nc = COMPLEX_ORACLE.len();
    let nc_u32 = nc as u32;
    let mut ca = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let mut cb = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let mut cc = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let mut ct = ctx.alloc_shared::<[f32; 2]>(nc).unwrap();
    let c_add = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_sub = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_mul = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_div = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_conj = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_abs = ctx.alloc_shared::<[f32; 2]>(nc).unwrap();
    let c_fma = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();
    let c_expi = ctx.alloc_shared::<[f32; 4]>(nc).unwrap();

    for (i, case) in COMPLEX_ORACLE.iter().enumerate() {
        ca.as_mut_slice::<[f32; 4]>(nc)[i] = case.a;
        cb.as_mut_slice::<[f32; 4]>(nc)[i] = case.b;
        cc.as_mut_slice::<[f32; 4]>(nc)[i] = case.c;
        ct.as_mut_slice::<[f32; 2]>(nc)[i] = case.theta;
    }

    // SAFETY: Disjoint `nc`-element complex buffers with exclusive GPU access until return.
    unsafe {
        ctx.dispatch_1d(
            &pipes[1],
            &[
                MetalBufferBinding::new(0, &ca),
                MetalBufferBinding::new(1, &cb),
                MetalBufferBinding::new(2, &cc),
                MetalBufferBinding::new(3, &ct),
                MetalBufferBinding::new(4, &c_add),
                MetalBufferBinding::new(5, &c_sub),
                MetalBufferBinding::new(6, &c_mul),
                MetalBufferBinding::new(7, &c_div),
                MetalBufferBinding::new(8, &c_conj),
                MetalBufferBinding::new(9, &c_abs),
                MetalBufferBinding::new(10, &c_fma),
                MetalBufferBinding::new(11, &c_expi),
            ],
            &[MetalBytesBinding::from_pod(12, &nc_u32)],
            nc,
            0,
        )
    }
    .expect("dispatch complex oracle");

    for (i, case) in COMPLEX_ORACLE.iter().enumerate() {
        check_complex_op(
            "dsc_add",
            case.label,
            c_add.as_slice::<[f32; 4]>(nc)[i],
            case.add,
            0.0,
        );
        check_complex_op(
            "dsc_sub",
            case.label,
            c_sub.as_slice::<[f32; 4]>(nc)[i],
            case.sub,
            0.0,
        );
        check_complex_op(
            "dsc_div",
            case.label,
            c_div.as_slice::<[f32; 4]>(nc)[i],
            case.div,
            0.0,
        );
        check_complex_op(
            "dsc_conj",
            case.label,
            c_conj.as_slice::<[f32; 4]>(nc)[i],
            case.conj,
            0.0,
        );
        check_real_op(
            "dsc_abs",
            case.label,
            c_abs.as_slice::<[f32; 2]>(nc)[i],
            case.abs,
            0.0,
        );
        check_complex_op(
            "dsc_exp_i",
            case.label,
            c_expi.as_slice::<[f32; 4]>(nc)[i],
            case.exp_i,
            1.0,
        );

        if let Some(exp_mul) = case.mul {
            check_complex_op(
                "dsc_mul",
                case.label,
                c_mul.as_slice::<[f32; 4]>(nc)[i],
                exp_mul,
                0.0,
            );
        }
        if let Some(exp_fma) = case.fma {
            check_complex_op(
                "dsc_fma",
                case.label,
                c_fma.as_slice::<[f32; 4]>(nc)[i],
                exp_fma,
                0.0,
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn current_rss_bytes() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [u32; 2],
        system_time: [u32; 2],
        policy: i32,
        suspend_count: i32,
    }

    const MACH_TASK_BASIC_INFO: u32 = 20;
    const MACH_TASK_BASIC_INFO_COUNT: u32 =
        (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;

    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut info = MachTaskBasicInfo::default();
    let mut count = MACH_TASK_BASIC_INFO_COUNT;

    // SAFETY: Queries read-only Mach task basic info for the current process into properly sized `info`.
    let kr = unsafe {
        task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            &mut info,
            &mut count,
        )
    };
    (kr == 0).then_some(info.resident_size)
}

#[cfg(not(target_os = "macos"))]
fn current_rss_bytes() -> Option<u64> {
    None
}

#[test]
fn metal_autoreleasepool_soak_maintains_flat_rss() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let msl = r#"
#include <metal_stdlib>
kernel void soak_bump(
    device uint* counter [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0) {
        counter[0] += 1u;
    }
}
"#;
    let pipe = ctx
        .get_or_compile_pipeline("cr10_soak_bump", msl, "soak_bump")
        .expect("compile soak_bump");

    let arena = SharedMetalArena::new(ctx);
    let mut buf_a = arena.lease::<u32>(64).expect("lease buf_a");
    let mut buf_b = arena.lease::<u32>(64).expect("lease buf_b");
    buf_a.as_mut_slice::<u32>(1)[0] = 0;
    buf_b.as_mut_slice::<u32>(1)[0] = 0;

    let default_iters: usize = if cfg!(debug_assertions) {
        2_000
    } else {
        100_000
    };
    let total_iters: usize = std::env::var("CAULDRUN_SOAK_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_iters);

    // Warm up Metal runtime internal pools before capturing baseline RSS.
    for _ in 0..500 {
        // SAFETY: Valid single-element buffer with exclusive access until wait.
        unsafe { ctx.dispatch_1d(&pipe, &[MetalBufferBinding::new(0, &buf_a)], &[], 1, 1) }
            .expect("warmup dispatch");
    }

    let rss_before = current_rss_bytes();
    buf_a.as_mut_slice::<u32>(1)[0] = 0;
    buf_b.as_mut_slice::<u32>(1)[0] = 0;

    // Exercise both synchronous `dispatch_1d` and double-buffered asynchronous `MetalFlight`
    // across `total_iters` command buffers (100,000 in release / CR10 gate).
    let pairs = total_iters / 2;
    for _ in 0..pairs {
        // SAFETY: Distinct buffers `buf_a` and `buf_b` overlapped across two async flights.
        let fa = unsafe {
            ctx.dispatch_1d_async(&pipe, &[MetalBufferBinding::new(0, &buf_a)], &[], 1, 1)
        }
        .expect("async soak A");
        let fb = unsafe {
            ctx.dispatch_1d_async(&pipe, &[MetalBufferBinding::new(0, &buf_b)], &[], 1, 1)
        }
        .expect("async soak B");

        fa.wait().expect("wait soak A");
        fb.wait().expect("wait soak B");
    }

    if total_iters % 2 == 1 {
        // SAFETY: Valid single-element buffer.
        unsafe { ctx.dispatch_1d(&pipe, &[MetalBufferBinding::new(0, &buf_a)], &[], 1, 1) }
            .expect("odd tail soak dispatch");
    }

    let got_total = buf_a.as_slice::<u32>(1)[0] + buf_b.as_slice::<u32>(1)[0];
    assert_eq!(got_total as usize, total_iters);

    if let (Some(before), Some(after)) = (rss_before, current_rss_bytes()) {
        let growth = after.saturating_sub(before);
        // 100k leaked command buffers would grow RSS by 50–200+ MiB; flat RSS stays << 16 MiB.
        assert!(
            growth < 16 * 1024 * 1024,
            "excessive RSS growth across {total_iters} Metal dispatches: before={before} B, after={after} B, growth={growth} B"
        );
    }
}
