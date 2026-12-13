// SPDX-License-Identifier: LGPL-3.0-or-later
//! Embedded CIE reference tables (see the crate's `data/NOTICE` for attribution).
//!
//! The default `cie-data` feature embeds the full catalog. Disabling it
//! leaves the compact D65 and CIE 1931 2° kernel defaults available.

use super::tables::{CieTable, default_tables, parse_cie_tables};

struct Entry {
    key: &'static str,
    text: &'static str,
    illuminant: Option<&'static str>,
}

#[cfg(feature = "cie-data")]
const CATALOG: &[Entry] = {
    macro_rules! entry {
        ($key:literal) => {
            entry!($key, None)
        };
        ($key:literal, $illuminant:expr) => {
            Entry {
                key: $key,
                text: include_str!(concat!("../../data/CIE/", $key)),
                illuminant: $illuminant,
            }
        };
    }

    include!("cie_catalog.in")
};

#[cfg(not(feature = "cie-data"))]
const CATALOG: &[Entry] = &[];

const OBSERVERS: &[(&str, &str)] = &[
    ("1964_10deg", "cmf/CIE_xyz_1964_10deg.json"),
    ("2006_2deg", "cmf/CIE_cfb_stv_2deg.json"),
    ("2006_10deg", "cmf/CIE_cfb_stv_10deg.json"),
];

/// Iterate over case-sensitive, slash-separated catalog keys in sorted order.
///
/// The catalog is empty when `cie-data` is disabled.
pub fn names() -> impl Iterator<Item = &'static str> {
    CATALOG.iter().map(|entry| entry.key)
}

/// Return the original DataCite JSON for a key from [`names`].
///
/// Returns `None` if the key is absent or `cie-data` is disabled.
pub fn text(key: &str) -> Option<&'static str> {
    let index = CATALOG.binary_search_by_key(&key, |entry| entry.key).ok()?;
    Some(CATALOG[index].text)
}

/// Parse the DataCite JSON for a key from [`names`].
///
/// Returns `None` under the same conditions as [`text`].
pub fn table(key: &str) -> Option<Result<CieTable, String>> {
    text(key).map(parse_cie_tables)
}

/// The default CIE 1931 2° observer as wavelengths in nm and XYZ rows.
/// Available with or without `cie-data`.
pub fn cmf_1931_2deg() -> (&'static [f64], &'static [[f64; 3]]) {
    let defaults = default_tables();
    (&defaults.cmf_wl, &defaults.cmf_xyz)
}

/// The default D65 illuminant as wavelengths in nm and relative spectral power.
/// Available with or without `cie-data`.
pub fn illuminant_d65() -> (&'static [f64], &'static [f64]) {
    let defaults = default_tables();
    (&defaults.illum_wl, &defaults.illum)
}

/// Get a named illuminant as wavelengths in nm and relative spectral power.
///
/// Names are case-sensitive (e.g. `A`, `D65`, `FL2`, `HP1`, `LED-B1`).
/// Where both grids exist, the short name selects the 1 nm file. Use
/// [`table`] to select a particular file by key. Only `D65` is available
/// when `cie-data` is disabled.
pub fn illuminant(name: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    illuminant_for(name, "illuminant")
}

pub(crate) fn illuminant_for(name: &str, field: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    if name == "D65" {
        let (wl, spd) = illuminant_d65();
        return Ok((wl.to_vec(), spd.to_vec()));
    }

    let entry = CATALOG.iter().find(|entry| entry.illuminant == Some(name));
    let Some(entry) = entry else {
        let mut valid = vec!["D65"];
        valid.extend(CATALOG.iter().filter_map(|entry| entry.illuminant));
        valid.sort_unstable();
        return Err(unknown_name(field, name, &valid));
    };

    let table = parse_cie_tables(entry.text)?;
    let columns = table.column_names();
    let spd = columns
        .into_iter()
        .find(|&column| column != "lambda")
        .and_then(|column| table.column(column))
        .ok_or_else(|| format!("CIE table {} has no spectral power column.", entry.key))?;
    Ok((wavelengths(&table)?.to_vec(), spd.to_vec()))
}

/// Get a named observer as wavelengths in nm and XYZ rows.
///
/// Supports `1931_2deg`, `1964_10deg`, `2006_2deg` and `2006_10deg`.
/// Only `1931_2deg` is available when `cie-data` is disabled.
pub fn observer(name: &str) -> Result<(Vec<f64>, Vec<[f64; 3]>), String> {
    if name == "1931_2deg" {
        let (wl, xyz) = cmf_1931_2deg();
        return Ok((wl.to_vec(), xyz.to_vec()));
    }

    let parsed = OBSERVERS
        .iter()
        .find(|(observer, _)| *observer == name)
        .and_then(|(_, key)| table(key));
    let Some(parsed) = parsed else {
        let mut valid = vec!["1931_2deg"];
        valid.extend(
            OBSERVERS
                .iter()
                .filter(|(_, key)| text(key).is_some())
                .map(|&(n, _)| n),
        );
        return Err(unknown_name("observer", name, &valid));
    };
    let parsed = parsed?;
    let [x, y, z] = parsed
        .xyz_column_names()?
        .map(|column| parsed.column(&column).expect("XYZ column found in table"));
    let xyz = x
        .iter()
        .zip(y)
        .zip(z)
        .map(|((&x, &y), &z)| [x, y, z])
        .collect();
    Ok((wavelengths(&parsed)?.to_vec(), xyz))
}

fn wavelengths(table: &CieTable) -> Result<&[f64], String> {
    table
        .lambda()
        .ok_or_else(|| "CIE table has no 'lambda' column.".to_string())
}

fn unknown_name(kind: &str, name: &str, valid: &[&str]) -> String {
    let feature_hint = if cfg!(feature = "cie-data") {
        ""
    } else {
        " Enable the 'cie-data' feature for the full catalog."
    };
    format!(
        "unknown {kind} {name:?} (supported names: {}).{feature_hint}",
        valid.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cie-data")]
    #[test]
    fn catalog_matches_files_and_every_table_parses() {
        use std::path::Path;

        fn json_keys(root: &Path, dir: &Path, keys: &mut Vec<String>) {
            for entry in dir.read_dir().unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    json_keys(root, &path, keys);
                } else if path.extension().is_some_and(|ext| ext == "json") {
                    keys.push(
                        path.strip_prefix(root)
                            .unwrap()
                            .to_str()
                            .unwrap()
                            .replace('\\', "/"),
                    );
                }
            }
        }

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/CIE");
        let mut keys = Vec::new();
        json_keys(&root, &root, &mut keys);
        keys.sort_unstable();
        assert_eq!(names().collect::<Vec<_>>(), keys);
        for key in keys {
            assert_eq!(
                text(&key).unwrap().as_bytes(),
                std::fs::read(root.join(&key)).unwrap()
            );
            table(&key)
                .unwrap()
                .unwrap_or_else(|err| panic!("{key}: {err}"));
        }
        assert!(table("missing.json").is_none());
    }

    #[cfg(feature = "cie-data")]
    #[test]
    fn named_tables_use_native_columns_and_the_preferred_grid() {
        let (wl, spd) = illuminant("A").unwrap();
        assert_eq!(
            (wl.len(), spd.len(), wl[0], spd[0]),
            (531, 531, 300.0, 0.930483)
        );
        let (wl, spd) = illuminant("FL2").unwrap();
        assert_eq!(
            (wl.len(), spd.len(), wl[1], spd[1]),
            (401, 401, 381.0, 1.24)
        );
        let coarse = table("sds/CIE_illum_FLs_FL2.json").unwrap().unwrap();
        assert_eq!(coarse.lambda().unwrap()[1], 385.0);
        assert_eq!(coarse.column("FL2").unwrap()[1], 1.48);
        for entry in CATALOG.iter().filter(|e| e.illuminant.is_some()) {
            let (wl, spd) = illuminant(entry.illuminant.unwrap()).unwrap();
            assert_eq!(wl.len(), spd.len(), "{}", entry.key);
            assert!(wl.windows(2).all(|pair| pair[0] < pair[1]), "{}", entry.key);
        }

        let (wl, xyz) = observer("1964_10deg").unwrap();
        assert_eq!((wl.len(), xyz.len(), wl[0]), (471, 471, 360.0));
        assert_eq!(xyz[0], [1.222e-7, 1.3398e-8, 5.35027e-7]);
        let (wl, xyz) = observer("2006_2deg").unwrap();
        assert_eq!((wl.len(), xyz.len(), wl[0]), (441, 441, 390.0));
        assert_eq!(xyz[0], [0.003769647, 0.0004146161, 0.0184726]);
        let (wl, xyz) = observer("2006_10deg").unwrap();
        assert_eq!((wl.len(), xyz.len(), wl[0]), (441, 441, 390.0));
        assert_eq!(xyz[0], [0.00295242, 0.0004076779, 0.01318752]);
    }

    #[test]
    fn defaults_are_available_and_errors_list_supported_names() {
        let (wl, xyz) = cmf_1931_2deg();
        assert_eq!((wl.len(), xyz.len(), wl[0]), (471, 471, 360.0));
        assert_eq!(xyz[0], [0.0001299, 3.917e-6, 0.0006061]);
        assert_eq!(observer("1931_2deg").unwrap(), (wl.to_vec(), xyz.to_vec()));
        let (wl, spd) = illuminant_d65();
        assert_eq!(
            (wl.len(), spd.len(), wl[0], spd[0]),
            (531, 531, 300.0, 0.0341)
        );
        assert_eq!(illuminant("D65").unwrap(), (wl.to_vec(), spd.to_vec()));

        let illum_err = illuminant("unsupported").unwrap_err();
        let cmf_err = observer("unsupported").unwrap_err();
        assert!(
            illum_err.contains("unknown illuminant \"unsupported\"") && illum_err.contains("D65")
        );
        assert!(
            cmf_err.contains("unknown observer \"unsupported\"") && cmf_err.contains("1931_2deg")
        );
        if cfg!(feature = "cie-data") {
            assert!(illum_err.contains("FL2") && illum_err.contains("LED-B1"));
            assert!(cmf_err.contains("1964_10deg") && cmf_err.contains("2006_10deg"));
        } else {
            assert_eq!(names().count(), 0);
            assert!(table("sds/CIE_std_illum_D65_S_D65.json").is_none());
            assert!(illuminant("FL2").unwrap_err().contains("cie-data"));
            assert!(observer("1964_10deg").unwrap_err().contains("cie-data"));
        }
    }
}
