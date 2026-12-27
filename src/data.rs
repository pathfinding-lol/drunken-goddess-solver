//! Ver.1.0.2 game data tables for Drunken Goddess Reflux (PUKEY GODDESS SHOT TRICK).
//!
//! The numbers here come from the public decode of the shipping game data and code
//! (see `reference/pukey-ai_game-rules.md` and `data/*.json`), cross-checked against the
//! installed game build 27430232.

/// Glass behaviour class. Drinks that share a class behave the same inside one turn.
///
/// * `M` - +1 ABV (Hellmouth and every 1-ABV house special)
/// * `Q` - +5 ABV (Hellquila and every 5-ABV house special)
/// * `W` - Water, -3 ABV, ignores per-glass multipliers (Demon's Blessing, Double/Triple)
/// * `H` - Hellspirytus, +9 ABV
/// * `A` - Astaquila, ABV equals Femme's alcohol at the moment the glass is resolved
///
/// The derived `Ord` order (M < Q < W < H < A) is the canonical order used in shelf keys.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum GlassKind {
    M,
    Q,
    W,
    H,
    A,
}

impl GlassKind {
    pub const ALL: [GlassKind; 5] = [GlassKind::M, GlassKind::Q, GlassKind::W, GlassKind::H, GlassKind::A];

    /// Fixed ABV, or `None` for Astaquila (follows Femme's current alcohol).
    pub fn abv(self) -> Option<i32> {
        match self {
            GlassKind::M => Some(1),
            GlassKind::Q => Some(5),
            GlassKind::W => Some(-3),
            GlassKind::H => Some(9),
            GlassKind::A => None,
        }
    }

    /// True when per-glass multipliers (Demon's Blessing, Double/Triple) are ignored.
    pub fn ignores_per_glass(self) -> bool {
        matches!(self, GlassKind::W)
    }

    /// True when the base ABV is Femme's alcohol at resolution time.
    pub fn follows_femme(self) -> bool {
        matches!(self, GlassKind::A)
    }

    pub fn code(self) -> char {
        match self {
            GlassKind::M => 'M',
            GlassKind::Q => 'Q',
            GlassKind::W => 'W',
            GlassKind::H => 'H',
            GlassKind::A => 'A',
        }
    }

    /// Short human label, e.g. `+5`, `Water -3`.
    pub fn label(self) -> &'static str {
        match self {
            GlassKind::M => "+1",
            GlassKind::Q => "+5",
            GlassKind::W => "Water -3",
            GlassKind::H => "Hellspirytus +9",
            GlassKind::A => "Astaquila (Femme's ABV)",
        }
    }

    /// Parse a drink key from the input JSON, a short code, or an ABV shorthand.
    ///
    /// Accepted: canonical drink keys (`hellmouth`, `hellquila`, `water`, `hellspirytus`,
    /// `lucifabsinthe`, `belphemead`, `asmoretto`, `satavodka`, `mammotreau`, `leviavit`,
    /// `beelzebourbon`, `astaquila`), the kind codes `M/Q/W/H/A`, and `+1`, `+5`, `-3`, `+9`.
    pub fn from_drink_key(raw: &str) -> Option<GlassKind> {
        let s = raw.trim().to_ascii_lowercase().replace(['_', ' '], "");
        let kind = match s.as_str() {
            "hellmouth" | "m" | "+1" | "1" | "weak" => GlassKind::M,
            "hellquila" | "q" | "+5" | "5" | "strong" => GlassKind::Q,
            "water" | "w" | "-3" => GlassKind::W,
            "hellspirytus" | "h" | "+9" | "9" => GlassKind::H,
            "astaquila" | "a" => GlassKind::A,
            "lucifabsinthe" | "belphemead" | "asmoretto" => GlassKind::M,
            "satavodka" | "mammotreau" | "leviavit" | "beelzebourbon" => GlassKind::Q,
            _ => return None,
        };
        Some(kind)
    }

    /// Canonical drink key for a class (used when printing shelves).
    pub fn canonical_key(self) -> &'static str {
        match self {
            GlassKind::M => "hellmouth",
            GlassKind::Q => "hellquila",
            GlassKind::W => "water",
            GlassKind::H => "hellspirytus",
            GlassKind::A => "astaquila",
        }
    }
}

// Trick indices (order of `TRICKS`).
pub const T_CHECK: usize = 0;
pub const T_DOUBLE_FIST: usize = 1;
pub const T_COOL_OFF: usize = 2;
pub const T_DEMONS_BLESSING: usize = 3;
pub const T_BELL: usize = 4;
pub const T_BREAKTHROUGH: usize = 5;
pub const T_DOPING: usize = 6;
pub const T_HEAVEN_OR_HELL: usize = 7;
pub const T_PUKEY_KISS: usize = 8;
pub const T_RESETTING_SHOT: usize = 9;
pub const NUM_TRICKS: usize = 10;

/// One Drunken Deception card. Ranks are `0..=3` (Lv.1 .. Lv.MAX).
#[derive(Clone, Debug)]
pub struct TrickDef {
    /// Stable key used in JSON (`check`, `doubleFist`, ...).
    pub key: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Required alcohol for ranks 0..3. For `offset_from_max`, these are offsets from your
    /// current max (Pukey Kiss: max - 4 / - 3 / - 2 / - 1).
    pub thresholds: [i32; 4],
    /// True for Pukey Kiss (threshold = max alcohol + value).
    pub offset_from_max: bool,
    /// `ProcPercent`: Check = extra reveal chance, Double-Fist = halve chance,
    /// Bell = two-glass chance, Breakthrough = check-draw chance, Resetting Shot = check chance.
    pub proc_pct: [i32; 4],
    /// `PrimaryValue`: Cool Off = alcohol removed, Demon's Blessing = ABV multiplier.
    pub primary: [i32; 4],
    /// `SecondaryValue`: Cool Off = max alcohol delta (negative), Breakthrough/Pukey Kiss/Resetting Shot
    /// = future Checks (only Pukey Kiss matters this turn: hand wipe).
    pub secondary: [i32; 4],
    /// Heaven or Hell: chance that the desired coin side comes up, per rank.
    pub hoh_hit: [f64; 4],
}

pub const TRICKS: [TrickDef; NUM_TRICKS] = [
    TrickDef {
        key: "check",
        name: "Check",
        thresholds: [1, 13, 25, 37],
        offset_from_max: false,
        proc_pct: [0, 30, 60, 90],
        primary: [0; 4],
        secondary: [0; 4],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "doubleFist",
        name: "Double-Fist",
        thresholds: [2, 14, 26, 38],
        offset_from_max: false,
        proc_pct: [0, 10, 25, 50],
        primary: [0; 4],
        secondary: [0; 4],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "coolOff",
        name: "Cool Off",
        thresholds: [2, 14, 26, 38],
        offset_from_max: false,
        proc_pct: [0; 4],
        primary: [-8, -8, -8, -10],
        secondary: [-3, -2, -1, -1],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "demonsBlessing",
        name: "Demon's Blessing",
        thresholds: [10, 22, 34, 46],
        offset_from_max: false,
        proc_pct: [0; 4],
        primary: [2, 3, 4, 5],
        secondary: [0; 4],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "bell",
        name: "Bell of Confusion",
        thresholds: [10, 22, 34, 46],
        offset_from_max: false,
        proc_pct: [50, 70, 90, 100],
        primary: [0; 4],
        secondary: [0; 4],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "breakthrough",
        name: "Breakthrough",
        thresholds: [2, 14, 26, 38],
        offset_from_max: false,
        proc_pct: [0, 50, 100, 100],
        primary: [0; 4],
        secondary: [0, 1, 1, 2],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "doping",
        name: "Doping",
        thresholds: [1, 13, 25, 37],
        offset_from_max: false,
        proc_pct: [0; 4],
        primary: [0; 4],
        secondary: [0; 4],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "heavenOrHell",
        name: "Heaven or Hell",
        thresholds: [2, 14, 26, 38],
        offset_from_max: false,
        proc_pct: [0; 4],
        primary: [0; 4],
        secondary: [0; 4],
        hoh_hit: [0.5, 0.7, 1.0, 1.0],
    },
    TrickDef {
        key: "pukeyKiss",
        name: "Pukey Kiss",
        thresholds: [-4, -3, -2, -1],
        offset_from_max: true,
        proc_pct: [0; 4],
        primary: [0; 4],
        secondary: [0, 1, 2, 3],
        hoh_hit: [0.0; 4],
    },
    TrickDef {
        key: "resettingShot",
        name: "Resetting Shot",
        thresholds: [2, 14, 26, 38],
        offset_from_max: false,
        proc_pct: [0, 25, 50, 100],
        primary: [0; 4],
        secondary: [0, 1, 1, 1],
        hoh_hit: [0.0; 4],
    },
];

/// Resolve a trick key (camelCase or snake_case) to its index.
pub fn trick_index(raw: &str) -> Option<usize> {
    let s: String = raw.chars().filter(|c| *c != '_' && *c != '-' && *c != ' ').flat_map(|c| c.to_lowercase()).collect();
    let idx = match s.as_str() {
        "check" => T_CHECK,
        "doublefist" => T_DOUBLE_FIST,
        "cooloff" => T_COOL_OFF,
        "demonsblessing" => T_DEMONS_BLESSING,
        "bell" | "bellofconfusion" => T_BELL,
        "breakthrough" => T_BREAKTHROUGH,
        "doping" => T_DOPING,
        "heavenorhell" | "hoh" => T_HEAVEN_OR_HELL,
        "pukeykiss" => T_PUKEY_KISS,
        "resettingshot" => T_RESETTING_SHOT,
        _ => return None,
    };
    Some(idx)
}

/// Active Femme rules that matter to the turn solver and the shelf dealer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuleSet {
    /// Double: ABV, coins and gauge x2.
    pub double: bool,
    /// Triple: ABV, coins and gauge x3.
    pub triple: bool,
    /// Demon's Decree: invert the alcohol Femme gains (positive becomes a reduction).
    pub demons_decree: bool,
    /// Last Call: Femme cannot bust unless she goes 10+ over her max; otherwise she lands 6 below.
    pub last_call: bool,
    /// Femme's Blessing: if both drink and your turn delta <= Femme's, your max drops by 10.
    pub femmes_blessing: bool,
    /// Brain Fog: all trick requirements +20.
    pub brain_fog: bool,
    /// Trick Tax: each trick costs 100 x coin multiplier.
    pub trick_tax: bool,
    /// Water Chaser: new shelves can turn into Water (30%).
    pub water_chaser: bool,
    /// Hellspirytus rule: new shelves can turn into Hellspirytus (Hellmouth 100%, strong 20%).
    pub hellspirytus: bool,
    /// Astaquila rule: Hellquila turns into Astaquila on new shelves.
    pub astaquila: bool,
    /// Sudden Death: new shelves only hold ABV 5 or 9.
    pub sudden_death: bool,
    /// Armageddon: new shelves are only Water and Hellspirytus.
    pub armageddon: bool,
}

impl RuleSet {
    /// ABV / coin / gauge multiplier from Double or Triple.
    pub fn rule_mult(&self) -> i32 {
        if self.triple {
            3
        } else if self.double {
            2
        } else {
            1
        }
    }

    /// True when any rule is active (grants one extra free Change in the real game).
    pub fn has_any(&self) -> bool {
        self.double
            || self.triple
            || self.demons_decree
            || self.last_call
            || self.femmes_blessing
            || self.brain_fog
            || self.trick_tax
            || self.water_chaser
            || self.hellspirytus
            || self.astaquila
            || self.sudden_death
            || self.armageddon
    }

    /// True when this rule changes the shelf dealing / transformation for new shelves.
    pub fn affects_shelf(&self) -> bool {
        self.water_chaser || self.hellspirytus || self.astaquila || self.sudden_death || self.armageddon
    }
}

/// Change (reroll) base cost by game level 1..4. Challenge mode is 50 (60 from round 11).
pub const REROLL_BASE_BY_LEVEL: [i32; 4] = [10, 20, 30, 40];
pub const CHALLENGE_REROLL_BASE: i32 = 50;
pub const CHALLENGE_REROLL_BASE_LATE: i32 = 60;

/// Player level table: (alcohol max, hand limit, lives). Level 1..20.
pub const PLAYER_LEVELS: [(i32, i32, i32); 20] = [
    (15, 2, 0),
    (16, 3, 0),
    (17, 3, 1),
    (18, 3, 1),
    (19, 3, 1),
    (20, 4, 2),
    (21, 4, 2),
    (22, 4, 2),
    (23, 4, 2),
    (24, 4, 3),
    (25, 5, 3),
    (26, 5, 3),
    (27, 5, 3),
    (28, 5, 3),
    (29, 5, 3),
    (30, 6, 3),
    (31, 6, 3),
    (32, 6, 3),
    (33, 6, 3),
    (34, 7, 3),
];

/// Overkill margin: Femme busting at max + 10 or more.
pub const OVERKILL_MARGIN: i32 = 10;
/// Femme's Blessing max penalty.
pub const FEMME_BLESSING_PENALTY: i32 = 10;
