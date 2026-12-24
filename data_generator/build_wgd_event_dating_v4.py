"""Upstream Plant WGD Event Dating & Phylogenetic Placement Benchmark Builder
(`plant-wgd-event-dating-v4` — Season 3 · 28-Species Extreme Pan-Plant Suite).

Extends `plant-wgd-event-dating-v3` (16 real species) to **28 real Ensembl Plants
Release 63 genomes** plus a **3-genome fragmented draft-assembly stress suite
(N50 ≈ 500 kb)** while keeping `train_public/` (3 species) **100% identical to v2/v3**
for zero-shot solver compatibility:

  - Public Train (3 species, identical to v2/v3):
      * Oryza sativa, Arabidopsis thaliana, Vitis vinifera
  - Dev-Blind (12 species — strictly anonymized as sp_01..sp_12 during grading):
      * v2/v3 core (10): sorghum_bicolor*, zea_mays, glycine_max, solanum_lycopersicum,
        populus_trichocarpa, brassica_rapa, prunus_persica*, cucumis_sativus*,
        medicago_truncatula, brachypodium_distachyon*
      * v4 new (2): coffea_canephora*, phaseolus_vulgaris
  - Sealed-Private (13 species — extreme clades, non-seed moss, basal angiosperms,
    slow woody clocks & gold-standard zero-WGD controls):
      * v3 outliers (3): malus_domestica, setaria_italica*, musa_acuminata
      * v4 new (10): physcomitrium_patens, amborella_trichopoda*, nymphaea_colorata,
        ananas_comosus*, hordeum_vulgare*, gossypium_raimondii, theobroma_cacao*,
        citrus_clementina*, beta_vulgaris*, eucalyptus_grandis
  - Fragmented Draft Stress Suite inside Private (3 cases, N50 ≈ 500 kb):
      * frag_wgd_pos (from real zea_mays, fresh salt)
      * frag_slow_woody (from real populus_trichocarpa, fresh salt)
      * frag_zero_wgd (from real prunus_persica, fresh salt)

  (* = zero lineage-specific WGD negative control relative to sister species)
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_generator.build_wgd_event_dating_v2 import (
    ATH_PROC,
    ATH_ROOT,
    CACHE_DIR,
    HIDDEN_WGD_EVENTS as V2_HIDDEN_WGD_EVENTS,
    PUBLIC_TRAIN_CONTEXTS,
    RICE_PILOT,
    SSD_DATA,
    _classify_duplication_modes,
    _compute_or_load_wgd_ks,
    _discover_diamond_synteny_anchors,
    _extract_cds_from_gff3_and_cds_fa,
    _hash_id,
    _load_maize_mcwhite_complexes,
    _load_plaza_anchors_with_id_map,
    _load_tomato_mcwhite_complexes,
    _select_ortholog_panel_cds,
    _transfer_complex_orthologs_diamond,
    _write_v2_species_bundle,
)
from data_generator.build_wgd_event_dating_v3 import (
    ENSEMBL_BASE,
    V3_NEW_HIDDEN_WGD_EVENTS,
    V3_NEW_SPECIES_SPECS,
    _extract_cds_from_ensembl_gff3_and_cds_fasta,
)

# --------------------------------------------------------------------------- #
# Split Assignments (strictly disjoint Dev-Blind vs Sealed-Private)
# --------------------------------------------------------------------------- #
TRAIN_SPECIES = ("oryza_sativa", "arabidopsis_thaliana", "vitis_vinifera")

DEV_BLIND_SPECIES = (
    "sorghum_bicolor",
    "zea_mays",
    "glycine_max",
    "solanum_lycopersicum",
    "populus_trichocarpa",
    "brassica_rapa",
    "prunus_persica",
    "cucumis_sativus",
    "medicago_truncatula",
    "brachypodium_distachyon",
    "coffea_canephora",
    "phaseolus_vulgaris",
)

PRIVATE_BLIND_SPECIES = (
    "malus_domestica",
    "setaria_italica",
    "musa_acuminata",
    "physcomitrium_patens",
    "amborella_trichopoda",
    "nymphaea_colorata",
    "ananas_comosus",
    "hordeum_vulgare",
    "gossypium_raimondii",
    "theobroma_cacao",
    "citrus_clementina",
    "beta_vulgaris",
    "eucalyptus_grandis",
)

# Fixed non-alphabetical permutation for strict Dev-Blind anonymization (sp_01..sp_12)
DEV_ANON_ORDER = (
    "coffea_canephora",
    "zea_mays",
    "prunus_persica",
    "brassica_rapa",
    "brachypodium_distachyon",
    "phaseolus_vulgaris",
    "solanum_lycopersicum",
    "cucumis_sativus",
    "glycine_max",
    "populus_trichocarpa",
    "sorghum_bicolor",
    "medicago_truncatula",
)
DEV_ANON_MAP = {sp: f"sp_{i + 1:02d}" for i, sp in enumerate(DEV_ANON_ORDER)}

# Clade grouping for worst-clade / macro-clade CVaR-25% scoring
SPECIES_CLADE_GROUP: dict[str, str] = {
    # Public train
    "oryza_sativa": "poaceae_grass",
    "arabidopsis_thaliana": "brassicaceae",
    "vitis_vinifera": "basal_rosid_vitales",
    # Dev-Blind
    "sorghum_bicolor": "poaceae_grass",
    "zea_mays": "poaceae_grass",
    "brachypodium_distachyon": "poaceae_grass",
    "glycine_max": "fabaceae",
    "medicago_truncatula": "fabaceae",
    "phaseolus_vulgaris": "fabaceae",
    "solanum_lycopersicum": "asterid",
    "coffea_canephora": "asterid",
    "populus_trichocarpa": "woody_slow_clock",
    "prunus_persica": "rosaceae_woody",
    "brassica_rapa": "brassicaceae",
    "cucumis_sativus": "cucurbit_caryophyllales",
    # Sealed-Private
    "setaria_italica": "poaceae_grass",
    "hordeum_vulgare": "poaceae_grass",
    "musa_acuminata": "non_grass_monocot",
    "ananas_comosus": "non_grass_monocot",
    "malus_domestica": "rosaceae_woody",
    "physcomitrium_patens": "non_seed_land_plant",
    "amborella_trichopoda": "basal_angiosperm",
    "nymphaea_colorata": "basal_angiosperm",
    "gossypium_raimondii": "malvaceae_myrtales",
    "theobroma_cacao": "malvaceae_myrtales",
    "eucalyptus_grandis": "malvaceae_myrtales",
    "citrus_clementina": "woody_slow_clock",
    "beta_vulgaris": "cucurbit_caryophyllales",
}

# Fragmented draft stress cases (N50 ≈ 500 kb), derived from 3 real blind genomes
FRAG_STRESS_SPECS: list[dict[str, Any]] = [
    {
        "case_id": "frag_wgd_pos",
        "source_species": "zea_mays",
        "role": "wgd_positive_young",
        "query_id": "FRAG_STRESS_01",
        "salt": "WGD_V4_FRAG_WGD_POS",
        "seed": 202641,
        "clade_group": "fragmented_draft_500kb",
    },
    {
        "case_id": "frag_slow_woody",
        "source_species": "populus_trichocarpa",
        "role": "slow_clock_woody",
        "query_id": "FRAG_STRESS_02",
        "salt": "WGD_V4_FRAG_SLOW_WOODY",
        "seed": 202642,
        "clade_group": "fragmented_draft_500kb",
    },
    {
        "case_id": "frag_zero_wgd",
        "source_species": "prunus_persica",
        "role": "zero_wgd_negative_control",
        "query_id": "FRAG_STRESS_03",
        "salt": "WGD_V4_FRAG_ZERO_WGD",
        "seed": 202643,
        "clade_group": "fragmented_draft_500kb",
    },
]

# --------------------------------------------------------------------------- #
# Common names & aliases for anonymization leakage regex checks
# --------------------------------------------------------------------------- #
SPECIES_COMMON_ALIASES: dict[str, list[str]] = {
    "oryza_sativa": ["oryza", "sativa", "rice"],
    "arabidopsis_thaliana": ["arabidopsis", "thaliana"],
    "vitis_vinifera": ["vitis", "vinifera", "grape"],
    "sorghum_bicolor": ["sorghum", "bicolor"],
    "zea_mays": ["zea_mays", "zea mays", "maize", "corn"],
    "glycine_max": ["glycine", "soybean"],
    "solanum_lycopersicum": ["solanum", "lycopersicum", "tomato"],
    "populus_trichocarpa": ["populus", "trichocarpa", "poplar"],
    "brassica_rapa": ["brassica", "rapa"],
    "prunus_persica": ["prunus", "persica", "peach"],
    "cucumis_sativus": ["cucumis", "sativus", "cucumber"],
    "medicago_truncatula": ["medicago", "truncatula"],
    "brachypodium_distachyon": ["brachypodium", "distachyon"],
    "coffea_canephora": ["coffea", "canephora", "coffee"],
    "phaseolus_vulgaris": ["phaseolus", "vulgaris"],
    "malus_domestica": ["malus", "domestica", "apple"],
    "setaria_italica": ["setaria", "italica", "foxtail"],
    "musa_acuminata": ["musa", "acuminata", "banana"],
    "physcomitrium_patens": ["physcomitrium", "patens", "physcomitrella"],
    "amborella_trichopoda": ["amborella", "trichopoda"],
    "nymphaea_colorata": ["nymphaea", "colorata", "waterlily", "water lily"],
    "ananas_comosus": ["ananas", "comosus", "pineapple"],
    "hordeum_vulgare": ["hordeum", "vulgare", "barley"],
    "gossypium_raimondii": ["gossypium", "raimondii", "cotton"],
    "theobroma_cacao": ["theobroma", "cacao", "cocoa"],
    "citrus_clementina": ["citrus", "clementina", "clementine"],
    "beta_vulgaris": ["beta_vulgaris", "beta vulgaris", "sugarbeet", "beet"],
    "eucalyptus_grandis": ["eucalyptus", "grandis"],
}

# --------------------------------------------------------------------------- #
# 12 NEW Real Ensembl Plants Release 63 Species Specifications
# --------------------------------------------------------------------------- #
V4_NEW_SPECIES_SPECS: list[dict[str, Any]] = [
    {
        "species": "coffea_canephora",
        "ensembl_dir": "coffea_canephora",
        "assembly": "AUK_PRJEB4211_v1",
        "gff3": "Coffea_canephora.AUK_PRJEB4211_v1.63.gff3.gz",
        "cds_fa": "Coffea_canephora.AUK_PRJEB4211_v1.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.50,
        "clade_group": "eudicot",
        "genome_citation": "Denoeud et al. (2014) Science 345:1181-1184 (doi:10.1126/science.1255274)",
        "wgd_citations": [
            "Denoeud et al. (2014) Science 345:1181-1184 (No lineage-specific WGD after core-eudicot gamma triplication)",
            "Jiao et al. (2012) Genome Biology 13:R3 (Core eudicot gamma ~122 Mya)",
        ],
    },
    {
        "species": "phaseolus_vulgaris",
        "ensembl_dir": "phaseolus_vulgaris",
        "assembly": "PhaVulg1_0",
        "gff3": "Phaseolus_vulgaris.PhaVulg1_0.63.gff3.gz",
        "cds_fa": "Phaseolus_vulgaris.PhaVulg1_0.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.00,
        "clade_group": "eudicot",
        "genome_citation": "Schmutz et al. (2014) Nature Genetics 46:707-713 (doi:10.1038/ng.3008)",
        "wgd_citations": [
            "Schmutz et al. (2014) Nature Genetics 46:707-713 (Phaseolus-Glycine split ~19 Mya; shared Papilionoideae WGD ~58 Mya, no recent Glycine-type WGD)",
            "Jiao et al. (2012) Genome Biology 13:R3 (Core eudicot gamma ~122 Mya)",
        ],
    },
    {
        "species": "physcomitrium_patens",
        "ensembl_dir": "physcomitrium_patens",
        "assembly": "Phypa_V3",
        "gff3": "Physcomitrium_patens.Phypa_V3.63.gff3.gz",
        "cds_fa": "Physcomitrium_patens.Phypa_V3.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 0.90,
        "clade_group": "non_seed",
        "genome_citation": "Lang et al. (2018) Plant Journal 93:515-535 (doi:10.1111/tpj.13801)",
        "wgd_citations": [
            "Lang et al. (2018) Plant Journal 93:515-535 (Two ancestral moss WGDs: WGD2 ~27-33 Mya and WGD1 ~40-48 Mya)",
            "Rensing et al. (2008) Science 319:64-69 (Moss paleopolyploidy ~30-60 Mya)",
            "Morris et al. (2018) PNAS 115:E2274-E2283 (Bryophyte-tracheophyte split ~450 Mya)",
        ],
    },
    {
        "species": "amborella_trichopoda",
        "ensembl_dir": "amborella_trichopoda",
        "assembly": "AMTR1.0",
        "gff3": "Amborella_trichopoda.AMTR1.0.63.gff3.gz",
        "cds_fa": "Amborella_trichopoda.AMTR1.0.cds.all.fa.gz",
        "min_genes_per_seq": 50,
        "ks_valley": 1.50,
        "clade_group": "basal",
        "genome_citation": "Amborella Genome Project (2013) Science 342:1241089 (doi:10.1126/science.1241089)",
        "wgd_citations": [
            "Amborella Genome Project (2013) Science 342:1241089 (Sister to all angiosperms; no lineage-specific WGD after ancestral epsilon ~192-210 Mya)",
            "Magallon et al. (2015) New Phytologist 207:437-453 (Amborella-mesangiosperm split ~175-195 Mya)",
        ],
    },
    {
        "species": "nymphaea_colorata",
        "ensembl_dir": "nymphaea_colorata_gca008831285v2rs",
        "assembly": "ASM883128v2",
        "gff3": "Nymphaea_colorata_gca008831285v2rs.ASM883128v2.63.gff3.gz",
        "cds_fa": "Nymphaea_colorata_gca008831285v2rs.ASM883128v2.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.10,
        "clade_group": "basal",
        "genome_citation": "Zhang et al. (2020) Nature 577:79-84 (doi:10.1038/s41586-019-1852-5)",
        "wgd_citations": [
            "Zhang et al. (2020) Nature 577:79-84 (Nymphaeales lineage-specific WGD ~90-115 Mya after Amborella divergence ~170 Mya)",
        ],
    },
    {
        "species": "ananas_comosus",
        "ensembl_dir": "ananas_comosus",
        "assembly": "F153",
        "gff3": "Ananas_comosus.F153.63.gff3.gz",
        "cds_fa": "Ananas_comosus.F153.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.10,
        "clade_group": "monocot",
        "genome_citation": "Ming et al. (2015) Nature Genetics 47:1435-1442 (doi:10.1038/ng.3435)",
        "wgd_citations": [
            "Ming et al. (2015) Nature Genetics 47:1435-1442 (Shared Poales sigma ~95-115 Mya and monocot tau ~120 Mya; lacked Poaceae rho ~70 Mya)",
        ],
    },
    {
        "species": "hordeum_vulgare",
        "ensembl_dir": "hordeum_vulgare",
        "assembly": "MorexV3_pseudomolecules_assembly",
        "gff3": "Hordeum_vulgare.MorexV3_pseudomolecules_assembly.63.gff3.gz",
        "cds_fa": "Hordeum_vulgare.MorexV3_pseudomolecules_assembly.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.25,
        "clade_group": "monocot",
        "genome_citation": "Mascher et al. (2021) Plant Cell 33:1888-1906 (doi:10.1093/plcell/koab077)",
        "wgd_citations": [
            "Mascher et al. (2017) Nature 544:427-433 (Shared Poaceae rho ~70 Mya; no lineage-specific WGD after Oryza-Hordeum split ~47 Mya)",
        ],
    },
    {
        "species": "gossypium_raimondii",
        "ensembl_dir": "gossypium_raimondii_gca025698545v1rs",
        "assembly": "ASM2569854v1",
        "gff3": "Gossypium_raimondii_gca025698545v1rs.ASM2569854v1.63.gff3.gz",
        "cds_fa": "Gossypium_raimondii_gca025698545v1rs.ASM2569854v1.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 0.70,
        "clade_group": "eudicot",
        "genome_citation": "Paterson et al. (2012) Nature 492:423-427 (doi:10.1038/nature11798)",
        "wgd_citations": [
            "Paterson et al. (2012) Nature 492:423-427 (Gossypium 5-6x paleodecaploidization ~16.6 Mya [13-20 Mya] + core eudicot gamma ~122 Mya)",
        ],
    },
    {
        "species": "theobroma_cacao",
        "ensembl_dir": "theobroma_cacao",
        "assembly": "Theobroma_cacao_20110822",
        "gff3": "Theobroma_cacao.Theobroma_cacao_20110822.63.gff3.gz",
        "cds_fa": "Theobroma_cacao.Theobroma_cacao_20110822.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.50,
        "clade_group": "eudicot",
        "genome_citation": "Argout et al. (2011) Nature Genetics 43:101-108 (doi:10.1038/ng.736)",
        "wgd_citations": [
            "Argout et al. (2011) Nature Genetics 43:101-108 (Woody Malvaceae gold standard; no post-gamma WGD)",
            "Jiao et al. (2012) Genome Biology 13:R3 (Core eudicot gamma ~122 Mya)",
        ],
    },
    {
        "species": "citrus_clementina",
        "ensembl_dir": "citrus_clementina",
        "assembly": "Citrus_clementina_v1.0",
        "gff3": "Citrus_clementina.Citrus_clementina_v1.0.63.gff3.gz",
        "cds_fa": "Citrus_clementina.Citrus_clementina_v1.0.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.50,
        "clade_group": "eudicot",
        "genome_citation": "Wu et al. (2014) Nature Biotechnology 32:656-662 (doi:10.1038/nbt.2906)",
        "wgd_citations": [
            "Wu et al. (2014) Nature Biotechnology 32:656-662 (No WGD since core-eudicot gamma hexaploidization)",
        ],
    },
    {
        "species": "beta_vulgaris",
        "ensembl_dir": "beta_vulgaris",
        "assembly": "RefBeet-1.2.2",
        "gff3": "Beta_vulgaris.RefBeet-1.2.2.63.gff3.gz",
        "cds_fa": "Beta_vulgaris.RefBeet-1.2.2.cds.all.fa.gz",
        "min_genes_per_seq": 500,
        "ks_valley": 1.50,
        "clade_group": "eudicot",
        "genome_citation": "Dohm et al. (2014) Nature 505:546-549 (doi:10.1038/nature12817)",
        "wgd_citations": [
            "Dohm et al. (2014) Nature 505:546-549 (Caryophyllales negative control; no lineage-specific WGD after core-eudicot gamma)",
        ],
    },
    {
        "species": "eucalyptus_grandis",
        "ensembl_dir": "eucalyptus_grandis",
        "assembly": "Egrandis1_0",
        "gff3": "Eucalyptus_grandis.Egrandis1_0.63.gff3.gz",
        "cds_fa": "Eucalyptus_grandis.Egrandis1_0.cds.all.fa.gz",
        "min_genes_per_seq": 100,
        "ks_valley": 1.10,
        "clade_group": "eudicot",
        "genome_citation": "Myburg et al. (2014) Nature 510:356-362 (doi:10.1038/nature13308)",
        "wgd_citations": [
            "Myburg et al. (2014) Nature 510:356-362 (Myrtales-lineage WGD ~109.9 Mya + core eudicot gamma ~122 Mya; high tandem expansion)",
        ],
    },
]

# Peer-reviewed citations for the 16 reused v1/v2/v3 species (so provenance_manifest covers ALL 28!)
EXISTING_V3_PROVENANCE: dict[str, dict[str, Any]] = {
    "oryza_sativa": {
        "assembly": "IRGSP-1.0",
        "ensembl_dir": "oryza_sativa",
        "gff3": "Oryza_sativa.IRGSP-1.0.63.gff3.gz",
        "genome_citation": "Kawahara et al. (2013) Rice 6:4 (doi:10.1186/1939-8433-6-4)",
        "wgd_truth_citations": ["Paterson et al. (2004) PNAS 101:9903-9908 (Poaceae rho ~70 Mya)"],
    },
    "arabidopsis_thaliana": {
        "assembly": "TAIR10",
        "ensembl_dir": "arabidopsis_thaliana",
        "gff3": "Arabidopsis_thaliana.TAIR10.63.gff3.gz",
        "genome_citation": "Arabidopsis Genome Initiative (2000) Nature 408:796-815",
        "wgd_truth_citations": ["Bowers et al. (2003) Nature 422:433-438 (Brassicaceae alpha ~45 Mya; gamma ~122 Mya)"],
    },
    "vitis_vinifera": {
        "assembly": "ASM3070453v1",
        "ensembl_dir": "vitis_vinifera",
        "gff3": "Vitis_vinifera.ASM3070453v1.63.gff3.gz",
        "genome_citation": "Jaillon et al. (2007) Nature 449:463-467",
        "wgd_truth_citations": ["Jaillon et al. (2007) Nature 449:463-467 (Core eudicot gamma ~122 Mya only)"],
    },
    "sorghum_bicolor": {
        "assembly": "Sorghum_bicolor_NCBIv3",
        "ensembl_dir": "sorghum_bicolor",
        "gff3": "Sorghum_bicolor.Sorghum_bicolor_NCBIv3.62.chr.gff3.gz",
        "genome_citation": "Paterson et al. (2009) Nature 457:551-556",
        "wgd_truth_citations": ["Paterson et al. (2009) Nature 457:551-556 (Shared Poaceae rho ~70 Mya only)"],
    },
    "zea_mays": {
        "assembly": "Zm-B73-REFERENCE-NAM-5.0",
        "ensembl_dir": "zea_mays",
        "gff3": "Zea_mays.Zm-B73-REFERENCE-NAM-5.0.62.chr.gff3.gz",
        "genome_citation": "Hufford et al. (2021) Science 373:655-662",
        "wgd_truth_citations": ["Swigonova et al. (2004) Genome Res 14:1916-1923 (Zea WGD ~11.9 Mya + rho ~70 Mya)"],
    },
    "glycine_max": {
        "assembly": "Glycine_max_v2.1",
        "ensembl_dir": "glycine_max",
        "gff3": "Glycine_max.Glycine_max_v2.1.63.gff3.gz",
        "genome_citation": "Schmutz et al. (2010) Nature 463:178-183",
        "wgd_truth_citations": ["Schmutz et al. (2010) Nature 463:178-183 (Glycine ~13 Mya + Papilionoideae ~58 Mya + gamma)"],
    },
    "solanum_lycopersicum": {
        "assembly": "SL3.0",
        "ensembl_dir": "solanum_lycopersicum",
        "gff3": "Solanum_lycopersicum.SL3.0.62.chr.gff3.gz",
        "genome_citation": "Tomato Genome Consortium (2012) Nature 485:635-641",
        "wgd_truth_citations": ["Tomato Genome Consortium (2012) Nature 485:635-641 (Solanaceae WGT ~67 Mya + gamma)"],
    },
    "populus_trichocarpa": {
        "assembly": "Pop_tri_v4",
        "ensembl_dir": "populus_trichocarpa",
        "gff3": "Populus_trichocarpa.Pop_tri_v4.63.gff3.gz",
        "genome_citation": "Tuskan et al. (2006) Science 313:1596-1604",
        "wgd_truth_citations": ["Tuskan et al. (2006) Science 313:1596-1604 (Slow-clock Salicoid WGD ~58 Mya + gamma)"],
    },
}

V4_NEW_HIDDEN_WGD_EVENTS: dict[str, dict[str, Any]] = {
    "coffea_canephora": {
        "query_id": "V4_TAXON_01",
        "clade": "eudicot",
        "sister_species": "solanum_lycopersicum",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 75.0, "median": 83.0, "max": 92.0},
        "outgroup_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "phaseolus_vulgaris": {
        "query_id": "V4_TAXON_02",
        "clade": "eudicot",
        "sister_species": "glycine_max",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 16.0, "median": 19.0, "max": 23.0},
        "outgroup_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Papilionoideae_WGD",
                "mya_min": 44.0,
                "mya_center": 58.0,
                "mya_max": 75.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": False,
            },
        ],
    },
    "physcomitrium_patens": {
        "query_id": "V4_TAXON_03",
        "clade": "non_seed",
        "sister_species": "arabidopsis_thaliana",
        "outgroup_species": "oryza_sativa",
        "sister_divergence_mya": {"min": 420.0, "median": 450.0, "max": 480.0},
        "outgroup_divergence_mya": {"min": 420.0, "median": 450.0, "max": 480.0},
        "has_lineage_specific_wgd": True,
        "events": [
            {
                "event_name": "Physcomitrium_WGD2",
                "mya_min": 22.0,
                "mya_center": 32.0,
                "mya_max": 44.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": True,
            },
            {
                "event_name": "Physcomitrium_WGD1",
                "mya_min": 36.0,
                "mya_center": 48.0,
                "mya_max": 68.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": False,
            },
        ],
    },
    "amborella_trichopoda": {
        "query_id": "V4_TAXON_04",
        "clade": "basal_angiosperm",
        "sister_species": "vitis_vinifera",
        "outgroup_species": "physcomitrium_patens",
        "sister_divergence_mya": {"min": 165.0, "median": 180.0, "max": 195.0},
        "outgroup_divergence_mya": {"min": 420.0, "median": 450.0, "max": 480.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Angiosperm_epsilon",
                "mya_min": 175.0,
                "mya_center": 205.0,
                "mya_max": 250.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "nymphaea_colorata": {
        "query_id": "V4_TAXON_05",
        "clade": "basal_angiosperm",
        "sister_species": "amborella_trichopoda",
        "outgroup_species": "physcomitrium_patens",
        "sister_divergence_mya": {"min": 155.0, "median": 170.0, "max": 185.0},
        "outgroup_divergence_mya": {"min": 420.0, "median": 450.0, "max": 480.0},
        "has_lineage_specific_wgd": True,
        "events": [
            {
                "event_name": "Nymphaeales_WGD",
                "mya_min": 80.0,
                "mya_center": 105.0,
                "mya_max": 128.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": True,
            },
        ],
    },
    "ananas_comosus": {
        "query_id": "V4_TAXON_06",
        "clade": "monocot",
        "sister_species": "oryza_sativa",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 90.0, "median": 100.0, "max": 112.0},
        "outgroup_divergence_mya": {"min": 130.0, "median": 145.0, "max": 160.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Poales_sigma",
                "mya_min": 88.0,
                "mya_center": 105.0,
                "mya_max": 122.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
            {
                "event_name": "Monocot_tau",
                "mya_min": 108.0,
                "mya_center": 125.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": False,
            },
        ],
    },
    "hordeum_vulgare": {
        "query_id": "V4_TAXON_07",
        "clade": "monocot",
        "sister_species": "oryza_sativa",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 41.0, "median": 47.0, "max": 53.0},
        "outgroup_divergence_mya": {"min": 130.0, "median": 145.0, "max": 160.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Poaceae_rho",
                "mya_min": 56.0,
                "mya_center": 70.0,
                "mya_max": 88.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "gossypium_raimondii": {
        "query_id": "V4_TAXON_08",
        "clade": "eudicot",
        "sister_species": "theobroma_cacao",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 50.0, "median": 60.0, "max": 70.0},
        "outgroup_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "has_lineage_specific_wgd": True,
        "events": [
            {
                "event_name": "Gossypium_decaploid",
                "mya_min": 11.5,
                "mya_center": 16.6,
                "mya_max": 24.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": True,
            },
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": False,
            },
        ],
    },
    "theobroma_cacao": {
        "query_id": "V4_TAXON_09",
        "clade": "eudicot",
        "sister_species": "arabidopsis_thaliana",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 72.0, "median": 82.0, "max": 92.0},
        "outgroup_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "citrus_clementina": {
        "query_id": "V4_TAXON_10",
        "clade": "eudicot",
        "sister_species": "arabidopsis_thaliana",
        "outgroup_species": "vitis_vinifera",
        "sister_divergence_mya": {"min": 78.0, "median": 88.0, "max": 98.0},
        "outgroup_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "beta_vulgaris": {
        "query_id": "V4_TAXON_11",
        "clade": "eudicot",
        "sister_species": "vitis_vinifera",
        "outgroup_species": "oryza_sativa",
        "sister_divergence_mya": {"min": 110.0, "median": 118.0, "max": 128.0},
        "outgroup_divergence_mya": {"min": 130.0, "median": 145.0, "max": 160.0},
        "has_lineage_specific_wgd": False,
        "events": [
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 100.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": True,
            },
        ],
    },
    "eucalyptus_grandis": {
        "query_id": "V4_TAXON_12",
        "clade": "eudicot",
        "sister_species": "vitis_vinifera",
        "outgroup_species": "oryza_sativa",
        "sister_divergence_mya": {"min": 110.0, "median": 117.0, "max": 125.0},
        "outgroup_divergence_mya": {"min": 130.0, "median": 145.0, "max": 160.0},
        "has_lineage_specific_wgd": True,
        "events": [
            {
                "event_name": "Myrtales_WGD",
                "mya_min": 92.0,
                "mya_center": 105.0,
                "mya_max": 118.0,
                "placement": "LINEAGE_SPECIFIC_WGD",
                "is_primary": True,
            },
            {
                "event_name": "Core_eudicot_gamma",
                "mya_min": 105.0,
                "mya_center": 122.0,
                "mya_max": 150.0,
                "placement": "SHARED_WGD",
                "is_primary": False,
            },
        ],
    },
}

ALL_V4_HIDDEN_WGD_EVENTS: dict[str, dict[str, Any]] = {
    **V2_HIDDEN_WGD_EVENTS,
    **V3_NEW_HIDDEN_WGD_EVENTS,
    **V4_NEW_HIDDEN_WGD_EVENTS,
}


def _get_valid_chrs(gff_p: Path, min_genes: int = 100) -> set[str]:
    cnt: Counter[str] = Counter()
    with gzip.open(gff_p, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            p = line.split("\t")
            if len(p) >= 9 and p[2] == "gene" and "biotype=protein_coding" in p[8]:
                cnt[p[0]] += 1
    return {k for k, v in cnt.items() if v >= min_genes}


def _compute_n50(lengths: list[int]) -> int:
    if not lengths:
        return 0
    s = sorted(lengths, reverse=True)
    half = sum(s) / 2.0
    acc = 0
    for ln in s:
        acc += ln
        if acc >= half:
            return int(ln)
    return int(s[-1])


def _fragment_genes_to_500kb_scaffolds(
    genes_df: pd.DataFrame,
    seed: int,
    target_low_bp: int = 380_000,
    target_high_bp: int = 620_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically split chromosome-level genes into ~500 kb unanchored scaffolds.

    Preserves exact gene sequences, strands, and relative within-scaffold gene order,
    while never splitting inside a gene body. Recomputes scaffold-local coordinates and
    gene_order=0..k-1 consistently.
    """
    rng = np.random.default_rng(seed)
    sorted_df = genes_df.sort_values(["chr", "start", "end"]).reset_index(drop=True)
    scaf_ids: list[str] = []
    scaf_starts: list[int] = []
    scaf_ends: list[int] = []
    scaf_orders: list[int] = []
    scaf_lengths: list[int] = []

    scaf_counter = 0
    for _, grp in sorted_df.groupby("chr", sort=True):
        starts = grp["start"].to_numpy(dtype=np.int64)
        ends = grp["end"].to_numpy(dtype=np.int64)
        n = len(starts)
        if n == 0:
            continue
        i = 0
        while i < n:
            scaf_counter += 1
            sid = f"SCAF_{scaf_counter:05d}"
            origin = int(starts[i])
            target_len = int(rng.integers(target_low_bp, target_high_bp + 1))
            j = i
            cur_max_end = int(ends[i])
            while j + 1 < n:
                nxt_start = int(starts[j + 1])
                span = cur_max_end - origin
                if span >= target_len and nxt_start > cur_max_end:
                    break
                j += 1
                if int(ends[j]) > cur_max_end:
                    cur_max_end = int(ends[j])
            # Append scaffold genes
            for ord_idx, k in enumerate(range(i, j + 1)):
                scaf_ids.append(sid)
                scaf_starts.append(int(starts[k] - origin + 1))
                scaf_ends.append(int(ends[k] - origin + 1))
                scaf_orders.append(ord_idx)
            scaf_lengths.append(int(cur_max_end - origin + 1))
            i = j + 1

    frag_df = sorted_df.copy()
    frag_df["chr"] = scaf_ids
    frag_df["start"] = scaf_starts
    frag_df["end"] = scaf_ends
    frag_df["gene_order"] = scaf_orders

    n50 = _compute_n50(scaf_lengths)
    stats = {
        "n_orig_chroms": int(sorted_df["chr"].nunique()),
        "n_scaffolds": len(scaf_lengths),
        "scaffold_n50_bp": n50,
        "scaffold_median_bp": int(np.median(scaf_lengths)),
        "scaffold_min_bp": int(min(scaf_lengths)),
        "scaffold_max_bp": int(max(scaf_lengths)),
        "total_gene_span_bp": int(sum(scaf_lengths)),
        "mean_genes_per_scaffold": round(float(len(frag_df) / max(len(scaf_lengths), 1)), 2),
    }
    return frag_df, stats


def _cds_multiset_sha256(fa_path: Path) -> str:
    """Order-independent SHA256 over CDS sequences only (for fragmentation verification)."""
    seqs: list[str] = []
    buf: list[str] = []
    with fa_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if buf:
                    seqs.append("".join(buf))
                    buf = []
            else:
                buf.append(line.strip())
        if buf:
            seqs.append("".join(buf))
    seqs.sort()
    h = hashlib.sha256()
    for s in seqs:
        h.update(s.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _write_v4_calibrations(env_data: Path) -> None:
    cal = {
        "benchmark_id": "plant-wgd-event-dating-v4",
        "season": "S3",
        "public_train_species": list(TRAIN_SPECIES),
        "dev_blind_count": len(DEV_BLIND_SPECIES),
        "private_blind_count": len(PRIVATE_BLIND_SPECIES),
        "fragmented_stress_count": len(FRAG_STRESS_SPECS),
        "total_real_species": 28,
        "clade_coverage": {
            "non_seed_land_plant": ["physcomitrium_patens"],
            "basal_angiosperm": ["amborella_trichopoda", "nymphaea_colorata"],
            "non_grass_monocot": ["musa_acuminata", "ananas_comosus"],
            "poaceae_grass": ["oryza_sativa", "brachypodium_distachyon", "hordeum_vulgare", "setaria_italica", "sorghum_bicolor", "zea_mays"],
            "brassicaceae": ["arabidopsis_thaliana", "brassica_rapa"],
            "fabaceae": ["glycine_max", "medicago_truncatula", "phaseolus_vulgaris"],
            "rosaceae_woody": ["prunus_persica", "malus_domestica"],
            "asterid": ["solanum_lycopersicum", "coffea_canephora"],
            "malvaceae_myrtales": ["gossypium_raimondii", "theobroma_cacao", "eucalyptus_grandis"],
            "woody_slow_clock": ["populus_trichocarpa", "citrus_clementina"],
            "cucurbit_caryophyllales": ["cucumis_sativus", "beta_vulgaris"],
            "basal_rosid_vitales": ["vitis_vinifera"],
        },
        "calibration_nodes_mya": {
            "bryophyte_angiosperm": {"min_mya": 420.0, "median_mya": 450.0, "max_mya": 480.0, "fossil_anchor": "Early land plant cryptospore/trilete spore fossils (Morris et al. 2018 PNAS)"},
            "amborella_mesangiosperm": {"min_mya": 165.0, "median_mya": 180.0, "max_mya": 195.0, "fossil_anchor": "Basal angiosperm crown calibration (Magallon et al. 2015)"},
            "nymphaeales_amborella": {"min_mya": 155.0, "median_mya": 170.0, "max_mya": 185.0, "fossil_anchor": "ANA-grade water lily divergence (Zhang et al. 2020 Nature)"},
            "monocot_eudicot": {"min_mya": 130.0, "median_mya": 145.0, "max_mya": 160.0, "fossil_anchor": "Tricolpate pollen & early monocot/eudicot crown fossils"},
            "commelinid_crown": {"min_mya": 102.0, "median_mya": 112.0, "max_mya": 122.0, "fossil_anchor": "Zingiberales-Poales Commelinid crown calibration (Magallon et al. 2015)"},
            "poales_bromeliaceae_poaceae": {"min_mya": 90.0, "median_mya": 100.0, "max_mya": 112.0, "fossil_anchor": "Bromeliaceae-Poaceae Poales crown calibration (Ming et al. 2015)"},
            "poaceae_crown": {"min_mya": 45.0, "median_mya": 50.0, "max_mya": 58.0, "fossil_anchor": "BOP-PACMAD phytolith & grass spikelet fossils"},
            "bop_triticeae_oryzoideae": {"min_mya": 41.0, "median_mya": 47.0, "max_mya": 53.0, "fossil_anchor": "BOP Triticeae-Oryzoideae calibration (Mascher et al. 2017)"},
            "bop_pooideae_oryzoideae": {"min_mya": 40.0, "median_mya": 46.0, "max_mya": 52.0, "fossil_anchor": "BOP Pooideae-Oryzoideae grass calibration (IBI 2010)"},
            "andropogoneae_div": {"min_mya": 11.5, "median_mya": 14.0, "max_mya": 16.5, "fossil_anchor": "Andropogoneae C4 grass expansion calibration"},
            "core_eudicot_crown": {"min_mya": 110.0, "median_mya": 117.0, "max_mya": 125.0, "fossil_anchor": "Pentapetalae / Gunneridae tricolporate crown calibration"},
            "asterid_rosid_div": {"min_mya": 105.0, "median_mya": 111.0, "max_mya": 118.0, "fossil_anchor": "Superasterid-Superrosid fossil calibration"},
            "lamiid_solanum_coffea": {"min_mya": 75.0, "median_mya": 83.0, "max_mya": 92.0, "fossil_anchor": "Gentianales-Solanales Lamiid divergence (Denoeud et al. 2014)"},
            "malvid_fabid_div": {"min_mya": 96.0, "median_mya": 103.0, "max_mya": 110.0, "fossil_anchor": "Rosid Malvid-Fabid divergence calibration"},
            "malvaceae_cotton_cacao": {"min_mya": 50.0, "median_mya": 60.0, "max_mya": 70.0, "fossil_anchor": "Gossypium-Theobroma Malvaceae divergence (Paterson et al. 2012)"},
            "malvales_brassicales_div": {"min_mya": 72.0, "median_mya": 82.0, "max_mya": 92.0, "fossil_anchor": "Malvales-Brassicales divergence (Argout et al. 2011)"},
            "sapindales_brassicales_div": {"min_mya": 78.0, "median_mya": 88.0, "max_mya": 98.0, "fossil_anchor": "Rutaceae-Brassicaceae divergence (Wu et al. 2014)"},
            "brassicaceae_lineage_div": {"min_mya": 20.0, "median_mya": 23.0, "max_mya": 28.0, "fossil_anchor": "Brassicaceae Lineage I-II crown calibration (Hohmann et al. 2015)"},
            "phaseoloid_glycine_phaseolus": {"min_mya": 16.0, "median_mya": 19.0, "max_mya": 23.0, "fossil_anchor": "Phaseolus-Glycine crown calibration (Schmutz et al. 2014)"},
            "amygdaloideae_div": {"min_mya": 52.0, "median_mya": 60.0, "max_mya": 68.0, "fossil_anchor": "Rosaceae Maleae-Amygdaleae fossil calibration (Xiang et al. 2017)"},
        },
        "public_reference_wgd_events": {
            "oryza_sativa": [{"event_name": "Poaceae_rho", "mya_range": [58.0, 82.0], "mya_center": 70.0, "placement": "SHARED_WGD"}],
            "arabidopsis_thaliana": [
                {"event_name": "Brassicaceae_alpha", "mya_range": [34.0, 56.0], "mya_center": 45.0, "placement": "LINEAGE_SPECIFIC_WGD"},
                {"event_name": "Core_eudicot_gamma", "mya_range": [105.0, 140.0], "mya_center": 122.0, "placement": "SHARED_WGD"},
            ],
            "vitis_vinifera": [{"event_name": "Core_eudicot_gamma", "mya_range": [105.0, 140.0], "mya_center": 122.0, "placement": "SHARED_WGD"}],
        },
    }
    (env_data / "species_tree_calibrations.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")


def _write_v4_harbor_metadata(task_dir: Path) -> None:
    task_toml = """version = "1.0"

[metadata]
benchmark_id = "plant-wgd-event-dating-v4"
season = "S3"
author_name = "AnnealingGroup"
difficulty = "extreme"
category = "evolutionary-genomics"
tags = ["wgd", "ohnolog", "synteny", "ksrates", "phylogenetic-placement", "pan-plant-28", "cvar25", "fragmented-draft-500kb", "season3"]

[verifier]
timeout_sec = 2400.0
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction_md = """# Upstream Plant WGD Event Dating & Phylogenetic Placement (`plant-wgd-event-dating-v4` · Season 3)

## 1. Benchmark Architecture (28 Real Ensembl Plants R63 Genomes + 3 Fragmented Draft Stress Tests)

- **`environment/data/train_public/` (3 species, identical to v2/v3)**:
  - *Oryza sativa*, *Arabidopsis thaliana*, *Vitis vinifera*
- **`tests/dev_blind/` (12 species — strictly anonymized as `sp_01 .. sp_12` by `verifier/grader_wgd_dating_v4.py`)**:
  - 6 clades spanning Poaceae, Fabaceae, Asterids, Brassicaceae, Rosaceae, Cucurbitaceae, and slow woody clocks (including 5 zero-lineage-specific-WGD negative controls).
- **`tests/private_blind/` (13 sealed species)**:
  - Non-seed land plant (*Physcomitrium patens*), basal angiosperms (*Amborella trichopoda*, *Nymphaea colorata*), non-grass monocots (*Musa acuminata*, *Ananas comosus*), paleodecaploid/nested woody (*Gossypium raimondii*, *Malus domestica*, *Eucalyptus grandis*), and gold-standard zero-WGD controls (*Theobroma cacao*, *Citrus clementina*, *Beta vulgaris*, *Hordeum vulgare*, *Setaria italica*).
- **`tests/fragmented_stress/` (3 draft-assembly stress tests, `N50 ≈ 500 kb`)**:
  - Deterministic ~500 kb scaffold splits of 1 young WGD positive (`frag_wgd_pos`), 1 slow-clock woody (`frag_slow_woody`), and 1 zero-WGD negative control (`frag_zero_wgd`).

## 2. Season 3 Scoring Formula (Worst-Clade CVaR-25% + Hard Topology Penalties)

```
score_100 = max(0.0, 0.70 * macro_clade_mean + 0.30 * worst_25pct_mean - 8.0 * n_severe_flagged_species)
```

where `severe_flagged_species` counts any test case emitting `TOPOLOGY_INVERSION*` or `FALSE_LINEAGE_SPECIFIC_WGD`.

## 3. CLI Evaluation

```bash
/usr/bin/python3 verifier/grader_wgd_dating_v4.py --script <solve.py> --split dev|private|both --timeout 120
```
"""
    (task_dir / "instruction.md").write_text(instruction_md, encoding="utf-8")

    test_sh = """#!/usr/bin/env bash
set -euo pipefail
SCRIPT_PATH="${1:-/workspace/solve.py}"
SPLIT="${2:-dev}"
TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${TASK_DIR}/../.." && pwd)"
/usr/bin/python3 "${PROJECT_ROOT}/verifier/grader_wgd_dating_v4.py" --script "${SCRIPT_PATH}" --split "${SPLIT}"
"""
    p = task_dir / "tests/test.sh"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(test_sh, encoding="utf-8")
    p.chmod(0o755)


def build_wgd_event_dating_v4(project_root: Path) -> dict[str, Any]:
    task_dir = project_root / "tasks" / "plant-wgd-event-dating-v4"
    env_data = task_dir / "environment/data"
    train_root = env_data / "train_public"
    dev_blind_root = task_dir / "tests/dev_blind"
    dev_truth_root = task_dir / "tests/dev_hidden_truth"
    priv_blind_root = task_dir / "tests/private_blind"
    priv_truth_root = task_dir / "tests/private_hidden_truth"
    frag_blind_root = task_dir / "tests/fragmented_stress"
    frag_truth_root = task_dir / "tests/fragmented_hidden_truth"

    for d in (env_data, dev_blind_root, dev_truth_root, priv_blind_root, priv_truth_root, frag_blind_root, frag_truth_root):
        d.mkdir(parents=True, exist_ok=True)

    _write_v4_calibrations(env_data)

    species_genes: dict[str, pd.DataFrame] = {}
    species_wgd: dict[str, pd.DataFrame] = {}
    species_modes: dict[str, dict[str, str]] = {}
    species_cplx: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # 1. Load 16 existing v1/v2/v3 species from PortableSSD caches
    # ------------------------------------------------------------------
    print("[v4] Loading 8 core v2 species from PortableSSD cache...")
    r_genes = pd.read_parquet(CACHE_DIR / "oryza_sativa_cds_v1.parquet")
    r_anchors = _load_plaza_anchors_with_id_map(
        Path("/Volumes/PortableSSD/rice_wgd_pilot/raw/plaza_anchorpoints_intra_species.osa.csv.gz"),
        set(r_genes["gene_id"]),
        Path("/Volumes/PortableSSD/rice_wgd_pilot/raw/plaza_id_conversion.osa.csv.gz"),
    )
    r_wgd = _compute_or_load_wgd_ks("oryza_sativa", r_genes, r_anchors, ks_valley=1.25)
    r_modes = _classify_duplication_modes(r_genes, r_wgd, "oryza_sativa")
    r_cplx_raw = set(pd.read_csv(RICE_PILOT / "rice_complex_partners.tsv", sep="\t")["gene_id"])
    r_cplx: set[str] = set()
    with gzip.open("/Volumes/PortableSSD/rice_wgd_pilot/raw/plaza_id_conversion.osa.csv.gz", "rt", errors="ignore") as fh:
        for line in fh:
            if line and line[0] != "#":
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[1] == "MSU-ID" and p[2].split(".")[0] in r_cplx_raw:
                    r_cplx.add(p[0].strip())
    species_genes["oryza_sativa"], species_wgd["oryza_sativa"], species_modes["oryza_sativa"], species_cplx["oryza_sativa"] = r_genes, r_wgd, r_modes, r_cplx

    a_genes = pd.read_parquet(CACHE_DIR / "arabidopsis_thaliana_cds_v1.parquet")
    a_anchors = _load_plaza_anchors_with_id_map(ATH_ROOT / "plaza/anchorpoints_intra_species.ath.csv.gz", set(a_genes["gene_id"]))
    a_wgd = _compute_or_load_wgd_ks("arabidopsis_thaliana", a_genes, a_anchors, ks_valley=1.35)
    a_modes = _classify_duplication_modes(a_genes, a_wgd, "arabidopsis_thaliana")
    a_cplx = set(pd.read_csv(ATH_PROC / "ath_complex_partners.tsv", sep="\t")["gene_id"])
    species_genes["arabidopsis_thaliana"], species_wgd["arabidopsis_thaliana"], species_modes["arabidopsis_thaliana"], species_cplx["arabidopsis_thaliana"] = a_genes, a_wgd, a_modes, a_cplx

    sly_root = SSD_DATA / "solanum_lycopersicum"
    s_genes = _extract_cds_from_gff3_and_cds_fa(
        sly_root / "reference/Solanum_lycopersicum.SL3.0.62.chr.gff3.gz",
        sly_root / "reference/Solanum_lycopersicum.SL3.0.cds.all.fa.gz",
        {str(i) for i in range(1, 13)},
        "solanum_lycopersicum",
    )
    s_anchors = _load_plaza_anchors_with_id_map(sly_root / "plaza/anchorpoints_intra_species.sly.csv.gz", set(s_genes["gene_id"]))
    s_wgd = _compute_or_load_wgd_ks("solanum_lycopersicum", s_genes, s_anchors, ks_valley=1.25)
    s_modes = _classify_duplication_modes(s_genes, s_wgd, "solanum_lycopersicum")
    s_cplx = _load_tomato_mcwhite_complexes(Path("/Volumes/PortableSSD/rice_wgd_pilot/raw"))
    species_genes["solanum_lycopersicum"], species_wgd["solanum_lycopersicum"], species_modes["solanum_lycopersicum"], species_cplx["solanum_lycopersicum"] = s_genes, s_wgd, s_modes, s_cplx

    zma_root = SSD_DATA / "zea_mays"
    z_genes = _extract_cds_from_gff3_and_cds_fa(
        zma_root / "reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.62.chr.gff3.gz",
        zma_root / "reference/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.cds.all.fa.gz",
        {str(i) for i in range(1, 11)},
        "zea_mays",
    )
    z_anchors = _load_plaza_anchors_with_id_map(zma_root / "plaza/anchorpoints_intra_species.zma.csv.gz", set(z_genes["gene_id"]))
    z_wgd = _compute_or_load_wgd_ks("zea_mays", z_genes, z_anchors, ks_valley=0.50)
    z_modes = _classify_duplication_modes(z_genes, z_wgd, "zea_mays")
    z_cplx = _load_maize_mcwhite_complexes(Path("/Volumes/PortableSSD/rice_wgd_pilot/raw"), zma_root / "plaza/id_conversion.zma.csv.gz")
    species_genes["zea_mays"], species_wgd["zea_mays"], species_modes["zea_mays"], species_cplx["zea_mays"] = z_genes, z_wgd, z_modes, z_cplx

    sbi_root = SSD_DATA / "sorghum_bicolor"
    sb_genes = _extract_cds_from_gff3_and_cds_fa(
        sbi_root / "reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.62.chr.gff3.gz",
        sbi_root / "reference/Sorghum_bicolor.Sorghum_bicolor_NCBIv3.cds.all.fa.gz",
        {str(i) for i in range(1, 11)},
        "sorghum_bicolor",
    )
    sb_anchors = _load_plaza_anchors_with_id_map(sbi_root / "plaza/anchorpoints_intra_species.sbi.csv.gz", set(sb_genes["gene_id"]))
    sb_wgd = _compute_or_load_wgd_ks("sorghum_bicolor", sb_genes, sb_anchors, ks_valley=1.25)
    sb_modes = _classify_duplication_modes(sb_genes, sb_wgd, "sorghum_bicolor")
    sb_cplx = _transfer_complex_orthologs_diamond(sb_genes, [("zma", z_genes, z_cplx), ("osa", r_genes, r_cplx)], "sorghum_bicolor")
    species_genes["sorghum_bicolor"], species_wgd["sorghum_bicolor"], species_modes["sorghum_bicolor"], species_cplx["sorghum_bicolor"] = sb_genes, sb_wgd, sb_modes, sb_cplx

    eudicot_refs = [("ath", a_genes, a_cplx), ("sly", s_genes, s_cplx)]
    monocot_refs = [("zma", z_genes, z_cplx), ("osa", r_genes, r_cplx)]
    all_refs = [("ath", a_genes, a_cplx), ("osa", r_genes, r_cplx), ("sly", s_genes, s_cplx)]

    for sp, ks_val in [("vitis_vinifera", 1.60), ("glycine_max", 0.35), ("populus_trichocarpa", 0.80)]:
        g_df = pd.read_parquet(CACHE_DIR / f"{sp}_cds_v1.parquet")
        anc_df = _discover_diamond_synteny_anchors(g_df, sp, min_chain_len=5, max_gap=25)
        w_df = _compute_or_load_wgd_ks(sp, g_df, anc_df, ks_valley=ks_val)
        m_map = _classify_duplication_modes(g_df, w_df, sp)
        cplx_set = _transfer_complex_orthologs_diamond(g_df, eudicot_refs, sp)
        species_genes[sp], species_wgd[sp], species_modes[sp], species_cplx[sp] = g_df, w_df, m_map, cplx_set

    print("[v4] Loading 8 v3 species from PortableSSD cache...")
    for spec in V3_NEW_SPECIES_SPECS:
        sp = spec["species"]
        ref_dir = SSD_DATA / sp / "reference"
        g_df = _extract_cds_from_ensembl_gff3_and_cds_fasta(ref_dir / spec["gff3"], ref_dir / spec["cds_fa"], spec["valid_chrs"], sp)
        anc_df = _discover_diamond_synteny_anchors(g_df, sp, min_chain_len=5, max_gap=25)
        w_df = _compute_or_load_wgd_ks(sp, g_df, anc_df, ks_valley=spec["ks_valley"])
        m_map = _classify_duplication_modes(g_df, w_df, sp)
        refs = monocot_refs if spec["clade_group"] == "monocot" else eudicot_refs
        cplx_set = _transfer_complex_orthologs_diamond(g_df, refs, sp)
        species_genes[sp], species_wgd[sp], species_modes[sp], species_cplx[sp] = g_df, w_df, m_map, cplx_set

    # ------------------------------------------------------------------
    # 2. Load/process 12 NEW v4 Ensembl Plants Release 63 real genomes
    # ------------------------------------------------------------------
    print("[v4] Loading/processing 12 NEW v4 Ensembl Plants R63 species...")
    v4_spec_by_sp = {s["species"]: s for s in V4_NEW_SPECIES_SPECS}
    for spec in V4_NEW_SPECIES_SPECS:
        sp = spec["species"]
        ref_dir = SSD_DATA / sp / "reference"
        gff_p = ref_dir / spec["gff3"]
        cds_p = ref_dir / spec["cds_fa"]
        if not gff_p.exists() or not cds_p.exists():
            raise FileNotFoundError(f"Missing Ensembl R63 files for {sp}: {gff_p}, {cds_p}")
        vchrs = _get_valid_chrs(gff_p, min_genes=spec["min_genes_per_seq"])
        print(f"[v4]   -> {sp} ({spec['assembly']}, {len(vchrs)} chr/scaf)...", flush=True)
        g_df = _extract_cds_from_ensembl_gff3_and_cds_fasta(gff_p, cds_p, vchrs, sp)
        anc_df = _discover_diamond_synteny_anchors(g_df, sp, min_chain_len=5, max_gap=25)
        w_df = _compute_or_load_wgd_ks(sp, g_df, anc_df, ks_valley=spec["ks_valley"])
        m_map = _classify_duplication_modes(g_df, w_df, sp)
        if spec["clade_group"] == "monocot":
            refs = monocot_refs
        elif spec["clade_group"] in ("non_seed", "basal"):
            refs = all_refs
        else:
            refs = eudicot_refs
        cplx_set = _transfer_complex_orthologs_diamond(g_df, refs, sp)
        species_genes[sp], species_wgd[sp], species_modes[sp], species_cplx[sp] = g_df, w_df, m_map, cplx_set

    # ------------------------------------------------------------------
    # 3. Build anonymized conserved ortholog CDS panels for all 28 species
    # ------------------------------------------------------------------
    all_28 = sorted(species_genes.keys())
    assert len(all_28) == 28, f"Expected 28 species, got {len(all_28)}"
    ortho_panels = {
        sp: _select_ortholog_panel_cds(species_genes[sp], f"REF_{idx:02d}", n_genes=1600)
        for idx, sp in enumerate(all_28)
    }

    # ------------------------------------------------------------------
    # 4. Write Public Train (3 species, IDENTICAL salts & panels to v2/v3!)
    # ------------------------------------------------------------------
    manifest: dict[str, Any] = {
        "benchmark_id": "plant-wgd-event-dating-v4",
        "season": "S3",
        "public_train": {},
        "dev_blind": {},
        "private_blind": {},
        "fragmented_stress": {},
    }
    for sp, ctx in PUBLIC_TRAIN_CONTEXTS.items():
        print(f"[v4] Writing train_public/{sp}...")
        manifest["public_train"][sp] = _write_v2_species_bundle(
            species=sp,
            genes_df=species_genes[sp],
            wgd_df=species_wgd[sp],
            modes_map=species_modes[sp],
            cplx_set=species_cplx[sp],
            sister_cds_text=ortho_panels[ctx["sister_species"]],
            outgroup_cds_text=ortho_panels[ctx["outgroup_species"]],
            species_context=ctx,
            salt=f"WGD_V2_TRAIN_{sp.upper()}",
            out_dir=train_root / sp,
            truth_dir=None,
            hidden_events_meta=None,
            include_train_labels=True,
        )

    # ------------------------------------------------------------------
    # 5. Write Dev-Blind (12 species) and Sealed-Private (13 species)
    # ------------------------------------------------------------------
    for split_name, sp_list, b_root, t_root in [
        ("dev_blind", DEV_BLIND_SPECIES, dev_blind_root, dev_truth_root),
        ("private_blind", PRIVATE_BLIND_SPECIES, priv_blind_root, priv_truth_root),
    ]:
        for sp in sp_list:
            meta = ALL_V4_HIDDEN_WGD_EVENTS[sp]
            salt = (
                f"WGD_V2_BLIND_{sp.upper()}"
                if sp in V2_HIDDEN_WGD_EVENTS
                else (f"WGD_V3_BLIND_{sp.upper()}" if sp in V3_NEW_HIDDEN_WGD_EVENTS else f"WGD_V4_BLIND_{sp.upper()}")
            )
            print(f"[v4] Writing {split_name}/{sp}...")
            manifest[split_name][sp] = _write_v2_species_bundle(
                species=sp,
                genes_df=species_genes[sp],
                wgd_df=species_wgd[sp],
                modes_map=species_modes[sp],
                cplx_set=species_cplx[sp],
                sister_cds_text=ortho_panels[meta["sister_species"]],
                outgroup_cds_text=ortho_panels[meta["outgroup_species"]],
                species_context=meta,
                salt=salt,
                out_dir=b_root / sp,
                truth_dir=t_root / sp,
                hidden_events_meta=meta,
                include_train_labels=False,
            )

    # ------------------------------------------------------------------
    # 6. Write Fragmented Draft Assembly Stress Suite (N50 ≈ 500 kb)
    # ------------------------------------------------------------------
    frag_manifest: dict[str, Any] = {}
    for fspec in FRAG_STRESS_SPECS:
        cid = fspec["case_id"]
        src_sp = fspec["source_species"]
        print(f"[v4] Writing fragmented_stress/{cid} (from {src_sp}, N50~500kb)...")
        frag_genes, frag_stats = _fragment_genes_to_500kb_scaffolds(species_genes[src_sp], seed=fspec["seed"])
        base_meta = ALL_V4_HIDDEN_WGD_EVENTS[src_sp]
        meta_copy = {
            **base_meta,
            "query_id": fspec["query_id"],
            "fragmented_source_species": src_sp,
            "fragmentation_role": fspec["role"],
            "scaffold_stats": frag_stats,
        }
        bundle_stats = _write_v2_species_bundle(
            species=cid,
            genes_df=frag_genes,
            wgd_df=species_wgd[src_sp],
            modes_map=species_modes[src_sp],
            cplx_set=species_cplx[src_sp],
            sister_cds_text=ortho_panels[base_meta["sister_species"]],
            outgroup_cds_text=ortho_panels[base_meta["outgroup_species"]],
            species_context=meta_copy,
            salt=fspec["salt"],
            out_dir=frag_blind_root / cid,
            truth_dir=frag_truth_root / cid,
            hidden_events_meta=meta_copy,
            include_train_labels=False,
        )
        orig_sha = _cds_multiset_sha256(dev_blind_root / src_sp / "cds_sequences.fa")
        frag_sha = _cds_multiset_sha256(frag_blind_root / cid / "cds_sequences.fa")
        assert orig_sha == frag_sha, f"CDS hash mismatch after fragmentation for {cid}!"
        assert bundle_stats["n_genes"] == len(species_genes[src_sp])
        frag_manifest[cid] = {
            "source_species": src_sp,
            "role": fspec["role"],
            "cds_multiset_sha256": frag_sha,
            "cds_matches_source_exact": True,
            **frag_stats,
            "n_genes": bundle_stats["n_genes"],
            "n_wgd_pairs": bundle_stats["n_wgd_pairs"],
        }
        manifest["fragmented_stress"][cid] = frag_manifest[cid]

    # ------------------------------------------------------------------
    # 7. Write Complete 28-Species Provenance Manifest
    # ------------------------------------------------------------------
    v3_spec_by_sp = {s["species"]: s for s in V3_NEW_SPECIES_SPECS}
    species_prov: dict[str, Any] = {}
    for sp in all_28:
        if sp in TRAIN_SPECIES:
            split = "train_public"
        elif sp in DEV_BLIND_SPECIES:
            split = "dev_blind"
        else:
            split = "private_blind"

        g_df = species_genes[sp]
        w_df = species_wgd[sp]
        if sp in v4_spec_by_sp:
            s = v4_spec_by_sp[sp]
            release = "Ensembl Plants Release 63"
            assembly = s["assembly"]
            gff_url = f"{ENSEMBL_BASE}/gff3/{s['ensembl_dir']}/{s['gff3']}"
            cds_url = f"{ENSEMBL_BASE}/fasta/{s['ensembl_dir']}/cds/{s['cds_fa']}"
            g_cit = s["genome_citation"]
            w_cit = s["wgd_citations"]
        elif sp in v3_spec_by_sp:
            s = v3_spec_by_sp[sp]
            release = "Ensembl Plants Release 63"
            assembly = s["assembly"]
            gff_url = f"{ENSEMBL_BASE}/gff3/{s['ensembl_dir']}/{s['gff3']}"
            cds_url = f"{ENSEMBL_BASE}/fasta/{s['ensembl_dir']}/cds/{s['cds_fa']}"
            g_cit = s["genome_citation"]
            w_cit = s["wgd_citations"]
        else:
            s = EXISTING_V3_PROVENANCE[sp]
            release = "Ensembl Plants Release 62/63 (local SSD verified)"
            assembly = s["assembly"]
            gff_url = f"{ENSEMBL_BASE}/gff3/{s['ensembl_dir']}/{s['gff3']}"
            cds_url = f"{ENSEMBL_BASE}/fasta/{s['ensembl_dir']}/cds/"
            g_cit = s["genome_citation"]
            w_cit = s["wgd_truth_citations"]

        meta = ALL_V4_HIDDEN_WGD_EVENTS.get(sp)
        species_prov[sp] = {
            "split": split,
            "clade_group": SPECIES_CLADE_GROUP[sp],
            "ensembl_release": release,
            "assembly": assembly,
            "download_status": "verified_local_ssd",
            "gff3_url": gff_url,
            "cds_fasta_url": cds_url,
            "n_chromosomes_or_scaffolds": int(g_df["chr"].nunique()),
            "n_protein_coding_genes": int(len(g_df)),
            "n_wgd_anchor_pairs": int(len(w_df)),
            "genome_citation": g_cit,
            "wgd_truth_citations": w_cit,
            "has_lineage_specific_wgd": meta["has_lineage_specific_wgd"] if meta else None,
            "sister_species": meta["sister_species"] if meta else PUBLIC_TRAIN_CONTEXTS[sp]["sister_species"],
            "outgroup_species": meta["outgroup_species"] if meta else PUBLIC_TRAIN_CONTEXTS[sp]["outgroup_species"],
            "sister_divergence_mya": meta["sister_divergence_mya"] if meta else PUBLIC_TRAIN_CONTEXTS[sp]["sister_divergence_mya"],
            "ground_truth_events": meta["events"] if meta else [],
        }

    provenance = {
        "benchmark_id": "plant-wgd-event-dating-v4",
        "season": "S3",
        "source_database": "Ensembl Plants Release 63 (https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-63/)",
        "data_integrity_statement": (
            "100% real public plant genome CDS sequences and GFF3 gene coordinates (28 real species). "
            "Zero synthetic sequences, zero fabricated coordinates. "
            "Fragmented stress suite deterministically splits real chromosome coordinates into ~500 kb scaffolds "
            "while preserving byte-identical CDS multisets."
        ),
        "n_total_real_species": 28,
        "split_counts": {
            "train_public": len(TRAIN_SPECIES),
            "dev_blind": len(DEV_BLIND_SPECIES),
            "private_blind": len(PRIVATE_BLIND_SPECIES),
            "fragmented_stress": len(FRAG_STRESS_SPECS),
        },
        "species": species_prov,
        "fragmented_stress": frag_manifest,
        "dev_anonymization_order_count": len(DEV_ANON_ORDER),
    }

    _write_v4_harbor_metadata(task_dir)
    (task_dir / "provenance_manifest.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    (priv_truth_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (priv_truth_root / "dev_anon_mapping.json").write_text(json.dumps(DEV_ANON_MAP, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[v4] Done! Built 28 real species + 3 fragmented N50~500kb stress cases.")
    return {"split_counts": provenance["split_counts"], "fragmented_stress": frag_manifest}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build_wgd_event_dating_v4(root), indent=2, ensure_ascii=False))
