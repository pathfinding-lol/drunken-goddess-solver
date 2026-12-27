//! Minimal UE 5.8 reflection helpers: FNamePool names, UObject class names, UStruct property
//! walking, TArray reads.
//!
//! Ported to read-only Rust from the MIT-licensed UE5 reflection engine in
//! `reference/memory_backend.h` and the object names used by the
//! `reference/pukey-ai_PukeyHelper_main.lua` mod. Only the pieces needed to read the turn state
//! are kept.

use super::process::Process;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// The offsets JSON embedded at build time (copy in `reference/offsets_27430232.json`).
const EMBEDDED_OFFSETS: &str = include_str!("../../reference/offsets_27430232.json");

/// RVAs and field offsets for one game build (schema 1.0.2, build 27430232).
#[derive(Clone, Debug)]
pub struct Offsets {
    pub schema_version: String,
    pub game_build: String,
    pub rva_run_manager: u64,
    pub rva_match_manager: u64,
    pub rva_fname_pool: u64,
    pub run_off1: u64,
    pub run_off2: u64,
    pub run_off3: u64,
    pub save_mirror_off: u64,
    pub match_off1: u64,
    pub match_off2: u64,
    pub player_fighter_off: u64,
    pub femme_fighter_off: u64,
    pub intox_comp_off: u64,
}

impl Offsets {
    /// Verified defaults for build 27430232 (Ver.1.0.2).
    pub fn builtin() -> Offsets {
        Offsets {
            schema_version: "1.0.2".into(),
            game_build: "27430232".into(),
            rva_run_manager: 0x89A1348,
            rva_match_manager: 0x899E630,
            rva_fname_pool: 0x884DB10,
            run_off1: 0x13D8,
            run_off2: 0x108,
            run_off3: 0xB0,
            save_mirror_off: 0x3D8,
            match_off1: 0x9F0,
            match_off2: 0x398,
            player_fighter_off: 0xB0,
            femme_fighter_off: 0xB8,
            intox_comp_off: 0x340,
        }
    }

    /// Parse the offsets JSON (`"0x..."` strings).
    pub fn from_json_str(text: &str) -> Result<Offsets, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("invalid offsets JSON: {e}"))?;
        let hex = |name: &str| -> Result<u64, String> {
            let raw = v
                .get(name)
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("offsets JSON is missing '{name}'"))?;
            parse_hex(raw).map_err(|e| format!("bad offset '{name}': {e}"))
        };
        let text_field = |name: &str, fallback: &str| -> String {
            v.get(name)
                .and_then(|x| x.as_str())
                .unwrap_or(fallback)
                .to_string()
        };
        let mut o = Offsets::builtin();
        o.schema_version = text_field("schemaVersion", &o.schema_version);
        o.game_build = text_field("gameBuild", &o.game_build);
        o.rva_run_manager = hex("rvaRunManager")?;
        o.rva_match_manager = hex("rvaMatchManager")?;
        o.rva_fname_pool = hex("rvaFNamePool")?;
        o.run_off1 = hex("runOff1")?;
        o.run_off2 = hex("runOff2")?;
        o.run_off3 = hex("runOff3")?;
        o.save_mirror_off = hex("saveMirrorOff")?;
        o.match_off1 = hex("matchOff1")?;
        o.match_off2 = hex("matchOff2")?;
        o.player_fighter_off = hex("playerFighterOff")?;
        o.femme_fighter_off = hex("femmeFighterOff")?;
        o.intox_comp_off = hex("intoxCompOff")?;
        Ok(o)
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "schemaVersion": self.schema_version,
            "gameBuild": self.game_build,
            "rvaRunManager": format!("0x{:X}", self.rva_run_manager),
            "rvaMatchManager": format!("0x{:X}", self.rva_match_manager),
            "rvaFNamePool": format!("0x{:X}", self.rva_fname_pool),
            "runOff1": format!("0x{:X}", self.run_off1),
            "runOff2": format!("0x{:X}", self.run_off2),
            "runOff3": format!("0x{:X}", self.run_off3),
            "saveMirrorOff": format!("0x{:X}", self.save_mirror_off),
            "matchOff1": format!("0x{:X}", self.match_off1),
            "matchOff2": format!("0x{:X}", self.match_off2),
            "playerFighterOff": format!("0x{:X}", self.player_fighter_off),
            "femmeFighterOff": format!("0x{:X}", self.femme_fighter_off),
            "intoxCompOff": format!("0x{:X}", self.intox_comp_off),
        })
    }
}

/// Offsets for the installed build. `REFLEX_SOLVER_OFFSETS` may point to another JSON file.
pub fn default_offsets() -> Offsets {
    let text = std::env::var("REFLEX_SOLVER_OFFSETS")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_else(|| EMBEDDED_OFFSETS.to_string());
    Offsets::from_json_str(&text).unwrap_or_else(|_| Offsets::builtin())
}

pub fn parse_hex(s: &str) -> Result<u64, String> {
    let t = s.trim();
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    u64::from_str_radix(t, 16).map_err(|e| format!("'{s}' is not hex: {e}"))
}

/// One reflected `FProperty` of a UClass / UScriptStruct.
#[derive(Clone, Debug)]
pub struct Prop {
    /// Byte offset from `0x44` of the FField (verified layout in `memory_backend.h`).
    pub offset: u64,
    /// For `StructProperty`: the UScriptStruct pointer at `FField + 0x70` (0 otherwise).
    pub struct_ptr: u64,
    /// FField class name, e.g. "IntProperty", "ObjectProperty", "BoolProperty", "ArrayProperty".
    pub type_name: String,
}

/// FName index -> (block index, byte offset within the block). Pure arithmetic, unit tested.
#[inline]
pub fn fname_slot(idx: u32) -> (u32, u32) {
    ((idx >> 16) & 0xFFFF, (idx & 0xFFFF) * 2)
}

/// Per-class property maps are cached because many objects share a class.
#[derive(Default, Debug, Clone, serde::Serialize)]
pub struct Ue5Stats {
    pub fname_pool_ok: bool,
    pub fname_pool_discovered_at: Option<u64>,
    pub fname_reads: u64,
    pub fname_misses: u64,
    pub struct_walks: u64,
}

pub struct Ue5<'a> {
    pub proc: &'a Process,
    pub offsets: Offsets,
    fname_cache: RefCell<HashMap<u32, Option<String>>>,
    prop_cache: RefCell<HashMap<u64, Rc<HashMap<String, Prop>>>>,
    pub stats: RefCell<Ue5Stats>,
}

impl<'a> Ue5<'a> {
    pub fn new(proc: &'a Process, offsets: Offsets) -> Self {
        Ue5 {
            proc,
            offsets,
            fname_cache: RefCell::new(HashMap::new()),
            prop_cache: RefCell::new(HashMap::new()),
            stats: RefCell::new(Ue5Stats::default()),
        }
    }

    #[inline]
    pub fn module_base(&self) -> u64 {
        self.proc.module_base()
    }

    // -----------------------------------------------------------------------
    // FName pool
    // -----------------------------------------------------------------------

    pub fn read_fname(&self, idx: u32) -> Option<String> {
        if idx > 0x1000_0000 {
            return None;
        }
        if let Some(hit) = self.fname_cache.borrow().get(&idx) {
            return hit.clone();
        }
        let out = self.read_fname_uncached(idx);
        self.stats.borrow_mut().fname_reads += 1;
        if out.is_none() {
            self.stats.borrow_mut().fname_misses += 1;
        }
        self.fname_cache.borrow_mut().insert(idx, out.clone());
        out
    }

    fn read_fname_uncached(&self, idx: u32) -> Option<String> {
        let pool_rva = self.offsets.rva_fname_pool;
        if pool_rva == 0 {
            return None;
        }
        let (block, byte_off) = fname_slot(idx);
        let entry_ptr_addr = self
            .module_base()
            .wrapping_add(pool_rva)
            .wrapping_add((block as u64) * 8);
        let block_ptr = self.proc.read_u64(entry_ptr_addr)?;
        if !Process::sane_ptr(block_ptr) {
            return None;
        }
        let off = block_ptr.wrapping_add(byte_off as u64);
        let hdr = self.proc.read_u16(off)?;
        let wide = (hdr & 1) != 0;
        let len = ((hdr >> 6) & 0x3FF) as usize;
        if len == 0 || len > 192 {
            return None;
        }
        if wide {
            let mut raw = vec![0u8; len * 2];
            if !self.proc.read_bytes(off + 2, &mut raw) {
                return None;
            }
            let units: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Some(String::from_utf16_lossy(&units))
        } else {
            let mut raw = vec![0u8; len];
            if !self.proc.read_bytes(off + 2, &mut raw) {
                return None;
            }
            Some(String::from_utf8_lossy(&raw).into_owned())
        }
    }

    /// FName index 0 must read "None"; proves the pool RVA is right.
    pub fn verify_fname_pool(&self) -> bool {
        let ok = self.read_fname(0).as_deref() == Some("None");
        self.stats.borrow_mut().fname_pool_ok = ok;
        ok
    }

    /// Scan +/- 0x60000 around the configured FNamePool RVA for a block whose first entry is "None".
    /// Same heuristic as `DiscoverFNamePool` in `memory_backend.h`.
    pub fn discover_fname_pool(&mut self) -> bool {
        if self.verify_fname_pool() {
            return true;
        }
        let half_win: u64 = 0x60000;
        let center = if self.offsets.rva_fname_pool != 0 {
            self.offsets.rva_fname_pool
        } else {
            0x884DB10
        };
        let start_rva = center.saturating_sub(half_win).max(0x1000);
        let end_rva = center.saturating_add(half_win);
        let chunk: usize = 0x10000;
        let mut buf = vec![0u8; chunk];
        let base = self.module_base();
        let mut rva = start_rva;
        while rva < end_rva {
            if self.proc.read_bytes(base.wrapping_add(rva), &mut buf) {
                let mut off = 0usize;
                while off + 8 <= chunk {
                    let blk0 = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
                    if Process::sane_ptr(blk0) {
                        let mut entry = [0u8; 6];
                        if self.proc.read_bytes(blk0, &mut entry) {
                            let hdr = u16::from_le_bytes([entry[0], entry[1]]);
                            let is_wide = (hdr & 1) != 0;
                            let len = ((hdr >> 6) & 0x3FF) as usize;
                            if !is_wide && len == 4 && &entry[2..6] == b"None" {
                                self.offsets.rva_fname_pool = rva + off as u64;
                                self.fname_cache.borrow_mut().clear();
                                self.stats.borrow_mut().fname_pool_discovered_at =
                                    Some(self.offsets.rva_fname_pool);
                                return self.verify_fname_pool();
                            }
                        }
                    }
                    off += 8;
                }
            }
            rva = rva.wrapping_add(chunk as u64);
            if rva > end_rva.saturating_add(chunk as u64) {
                break;
            }
        }
        false
    }

    // -----------------------------------------------------------------------
    // Objects and classes
    // -----------------------------------------------------------------------

    /// UObject::ClassPrivate (+0x10) -> UClass::NamePrivate (+0x18) -> FName.
    pub fn class_name_of(&self, obj: u64) -> Option<String> {
        if !Process::sane_ptr(obj) {
            return None;
        }
        let cls = self.proc.read_u64(obj + 0x10)?;
        if !Process::sane_ptr(cls) {
            return None;
        }
        let name_idx = self.proc.read_u32(cls + 0x18)?;
        self.read_fname(name_idx)
    }

    /// UObject::NamePrivate (+0x18) -> object FName (diagnostics only).
    pub fn object_name_of(&self, obj: u64) -> Option<String> {
        if !Process::sane_ptr(obj) {
            return None;
        }
        let name_idx = self.proc.read_u32(obj + 0x18)?;
        self.read_fname(name_idx)
    }

    /// Walk a UClass / UScriptStruct and all super structs, resolving fields by exact UE name.
    /// Mirrors `WalkUStructProperties` from `memory_backend.h` (verified live on UE 5.5-5.8).
    pub fn walk_ustruct_props(&self, ustruct: u64) -> HashMap<String, Prop> {
        let mut out: HashMap<String, Prop> = HashMap::new();
        if !Process::sane_ptr(ustruct) {
            return out;
        }
        self.stats.borrow_mut().struct_walks += 1;
        let mut cur = ustruct;
        let mut depth = 0;
        while Process::sane_ptr(cur) && depth < 8 {
            depth += 1;
            if let Some(cname_idx) = self.proc.read_u32(cur + 0x18) {
                if let Some(cname) = self.read_fname(cname_idx) {
                    if matches!(
                        cname.as_str(),
                        "Object"
                            | "Actor"
                            | "ActorComponent"
                            | "SceneComponent"
                            | "Subsystem"
                            | "GameInstanceSubsystem"
                            | "WorldSubsystem"
                            | "SaveGame"
                    ) {
                        break;
                    }
                }
            }
            let mut f = self.proc.read_u64(cur + 0x50).unwrap_or(0);
            let mut seen = 0usize;
            while Process::sane_ptr(f) && seen < 256 {
                seen += 1;
                let Some(fname_idx) = self.proc.read_u32(f + 0x20) else { break };
                let Some(prop_off) = self.proc.read_i32(f + 0x44) else { break };
                if (0..0x4000).contains(&prop_off) {
                    if let Some(pname) = self.read_fname(fname_idx) {
                        if !pname.is_empty() && !out.contains_key(&pname) {
                            let mut type_name = String::new();
                            let mut struct_ptr = 0u64;
                            if let Some(fcls) = self.proc.read_u64(f + 0x08) {
                                if Process::sane_ptr(fcls) {
                                    if let Some(tidx) = self.proc.read_u32(fcls + 0x08) {
                                        if let Some(tn) = self.read_fname(tidx) {
                                            type_name = tn;
                                        }
                                    }
                                }
                            }
                            if type_name == "StructProperty" {
                                struct_ptr = self.proc.read_u64(f + 0x70).unwrap_or(0);
                            }
                            out.insert(
                                pname,
                                Prop { offset: prop_off as u64, struct_ptr, type_name },
                            );
                        }
                    }
                }
                let Some(next) = self.proc.read_u64(f + 0x18) else { break };
                if next == f || !Process::sane_ptr(next) {
                    break;
                }
                f = next;
            }
            let Some(super_s) = self.proc.read_u64(cur + 0x40) else { break };
            if super_s == 0 || super_s == cur || !Process::sane_ptr(super_s) {
                break;
            }
            cur = super_s;
        }
        out
    }

    /// Property map for a UClass / UScriptStruct pointer, cached by pointer.
    pub fn props_of_struct(&self, ustruct: u64) -> Rc<HashMap<String, Prop>> {
        if let Some(hit) = self.prop_cache.borrow().get(&ustruct) {
            return Rc::clone(hit);
        }
        let map = Rc::new(self.walk_ustruct_props(ustruct));
        self.prop_cache.borrow_mut().insert(ustruct, Rc::clone(&map));
        map
    }

    /// Property map for an object's class.
    pub fn object_props(&self, obj: u64) -> Option<Rc<HashMap<String, Prop>>> {
        if !Process::sane_ptr(obj) {
            return None;
        }
        let cls = self.proc.read_u64(obj + 0x10)?;
        if !Process::sane_ptr(cls) {
            return None;
        }
        Some(self.props_of_struct(cls))
    }

    /// Read a TArray of UObject pointers at `arr_addr`: data pointer at +0x00, count at +0x08.
    /// Returns None when the header looks wrong; an empty array yields Some(vec![]).
    pub fn read_tarray_ptrs(&self, arr_addr: u64) -> Option<Vec<u64>> {
        if !Process::sane_ptr(arr_addr) {
            return None;
        }
        let data = self.proc.read_u64(arr_addr)?;
        let count = self.proc.read_i32(arr_addr + 8)?;
        if !(0..=512).contains(&count) {
            return None;
        }
        if count == 0 {
            return Some(Vec::new());
        }
        if !Process::sane_ptr(data) {
            return None;
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as u64 {
            out.push(self.proc.read_u64(data.wrapping_add(i * 8))?);
        }
        Some(out)
    }

    // -----------------------------------------------------------------------
    // Known globals / subsystems (fixed RVAs from the offsets table)
    // -----------------------------------------------------------------------

    /// UWorld* from the MatchManager global (`rvaMatchManager`).
    pub fn world_ptr(&self) -> Option<u64> {
        let w = self.proc.read_u64(self.module_base().wrapping_add(self.offsets.rva_match_manager))?;
        Process::sane_ptr(w).then_some(w)
    }

    /// Progress subsystem (`BCS_PlayerProgressSubsystem`) through the run-manager pointer chain.
    pub fn run_state_ptr(&self) -> Option<u64> {
        let base = self.module_base();
        let p0 = self.proc.read_u64(base.wrapping_add(self.offsets.rva_run_manager))?;
        if !Process::sane_ptr(p0) {
            return None;
        }
        let p1 = self.proc.read_u64(p0 + self.offsets.run_off1)?;
        let p2 = self.proc.read_u64(p1 + self.offsets.run_off2)?;
        let p3 = self.proc.read_u64(p2 + self.offsets.run_off3)?;
        if self.class_name_of(p3).as_deref() == Some("BCS_PlayerProgressSubsystem") {
            Some(p3)
        } else {
            None
        }
    }

    /// Find a world subsystem by class name in UWorld's subsystem map.
    /// Map data pointer at `world + matchOff1`, element count at `+8`, element stride 0x18,
    /// subsystem pointer at element + 8. The configured `matchOff2` slot is only tried first as
    /// a hint; the class name is always verified.
    pub fn find_world_subsystem(&self, world: u64, class_name: &str) -> Option<u64> {
        if !Process::sane_ptr(world) {
            return None;
        }
        let map = world.wrapping_add(self.offsets.match_off1);
        let arr = self.proc.read_u64(map)?;
        let num = self.proc.read_i32(map + 8)?;
        if !Process::sane_ptr(arr) || !(1..=1024).contains(&num) {
            return None;
        }
        const STRIDE: u64 = 0x18;
        let try_index = |i: i64| -> Option<u64> {
            if i < 0 || i >= num as i64 {
                return None;
            }
            let elem = arr.wrapping_add((i as u64) * STRIDE);
            let sub = self.proc.read_u64(elem + 8)?;
            if !Process::sane_ptr(sub) {
                return None;
            }
            (self.class_name_of(sub).as_deref() == Some(class_name)).then_some(sub)
        };
        if self.offsets.match_off2 >= 8 && (self.offsets.match_off2 - 8) % STRIDE == 0 {
            let hint = ((self.offsets.match_off2 - 8) / STRIDE) as i64;
            if let Some(s) = try_index(hint) {
                return Some(s);
            }
        }
        for i in 0..num as i64 {
            if let Some(s) = try_index(i) {
                return Some(s);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_embed_parses() {
        let o = Offsets::from_json_str(EMBEDDED_OFFSETS).expect("embedded offsets parse");
        assert_eq!(o.game_build, "27430232");
        assert_eq!(o.rva_match_manager, 0x899E630);
        assert_eq!(o.rva_fname_pool, 0x884DB10);
        assert_eq!(o.match_off1, 0x9F0);
        assert_eq!(o.intox_comp_off, 0x340);
    }

    #[test]
    fn fname_slot_math() {
        assert_eq!(fname_slot(0), (0, 0));
        assert_eq!(fname_slot(0x0001_0000), (1, 0));
        assert_eq!(fname_slot(0x0002_0003), (2, 6));
    }
}
