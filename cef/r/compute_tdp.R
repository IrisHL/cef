suppressPackageStartupMessages({
  library(argparse)
  library(ARIbrain)
  library(RNifti)
  library(glue)
})

parser <- ArgumentParser(description = "TDP clustering on voxel-wise p-value maps.")

parser$add_argument("scan_pairs_csv",
                    help = "Path to the CSV file containing scan pairs and file paths.")
parser$add_argument("output_dir",
                    help = "Path to the directory where results will be saved.")
parser$add_argument("--tdp_threshold", type = "double", default = 0.9,
                    help = "TDP lower bound for reported clusters [default: %(default)s]. Must be in (0, 1).")
parser$add_argument("--tau", type = "double", default = 0.1,
                    help = "Cluster-forming significance level for ARI [default: %(default)s]. Must be in (0, 1).")
parser$add_argument("--connectivity", type = "integer", default = 26,
                    choices = c(6L, 18L, 26L),
                    help = "Voxel connectivity for clustering: 6, 18, or 26 [default: %(default)s].")
parser$add_argument("--tumor_label", type = "integer", default = 2,
                    help = "Integer label in the segmentation NIfTI for the tumour [default: %(default)s].")
parser$add_argument("--no-save-tdp", action = "store_false", dest = "save_tdp",
                    help = "Suppress saving the TDP NIfTI maps.")

opts <- parser$parse_args()

tumor_segment <- opts$tumor_label

if (!file.exists(opts$scan_pairs_csv))
  stop(glue("Input file not found: {opts$scan_pairs_csv}"), call. = FALSE)
if (opts$tdp_threshold <= 0 || opts$tdp_threshold >= 1)
  stop("--tdp_threshold must be in (0, 1).", call. = FALSE)
if (opts$tau <= 0 || opts$tau >= 1)
  stop("--tau must be in (0, 1).", call. = FALSE)
if (file.exists(opts$output_dir) && !dir.exists(opts$output_dir))
  stop(glue("Output path exists but is a file: {opts$output_dir}"), call. = FALSE)

compute_tdp <- function(scan_csv_path, output_dir, tdp_threshold, tau, connectivity, save_tdp = TRUE) {
  out_tdp   <- file.path(output_dir, "tdp_maps")
  out_stats <- file.path(output_dir, "cluster_stats")
  if (save_tdp) dir.create(out_tdp, recursive = TRUE, showWarnings = FALSE)
  dir.create(out_stats, recursive = TRUE, showWarnings = FALSE)

  scan_pairs <- read.csv(scan_csv_path, stringsAsFactors = FALSE)
  cat("Loaded", nrow(scan_pairs), "row(s) from", scan_csv_path, "\n")

  for (i in seq_len(nrow(scan_pairs))) {
    cat("\n---\n")
    row <- as.list(scan_pairs[i, ])
    pid          <- row$patient_id
    bl           <- as.character(row$baseline_date)
    fu           <- as.character(row$followup_date)
    pval_file    <- as.character(row$pvalue_path)
    resid_file   <- as.character(row$residual_path)
    mask_bl      <- as.character(row$baseline_seg_path)
    mask_fu      <- as.character(row$followup_seg_path)
    template_file <- as.character(row$baseline_path)

    cat(glue("▶  {pid}: {bl} → {fu}\n"))

    required_files <- c(
      pvalue_path       = pval_file,
      residual_path     = resid_file,
      baseline_seg_path = mask_bl,
      followup_seg_path = mask_fu,
      baseline_path     = template_file
    )

    if (any(is.na(required_files) | required_files == "NA" | required_files == "")) {
      cat("❌ One or more paths are NA or empty. Skipping.\n")
      next
    }

    missing_files <- required_files[!file.exists(required_files)]
    if (length(missing_files) > 0) {
      cat("❌ Files not found:\n")
      for (nm in names(missing_files)) cat(sprintf("   %s: %s\n", nm, missing_files[[nm]]))
      next
    }

    tdp_path <- file.path(out_tdp, glue("{pid}_{bl}_{fu}_tdp.nii.gz"))
    if (file.exists(tdp_path)) {
      cat("⚠  TDP map already exists. Skipping.\n")
      next
    }

    Pmap      <- tryCatch(readNifti(pval_file),  error = function(e) NULL)
    Residuals <- tryCatch(readNifti(resid_file), error = function(e) NULL)
    if (is.null(Pmap) || is.null(Residuals)) {
      cat("❌ Failed to load p-value map or residuals. Skipping.\n")
      next
    }

    # Tumour mask union (always)
    mask1         <- readNifti(mask_bl) == tumor_segment
    mask2         <- readNifti(mask_fu) == tumor_segment
    analysis_mask <- mask1 | mask2

    template <- readNifti(template_file)

    # Volumes
    baseline_volume <- sum(mask1)
    followup_volume <- sum(mask2)
    union_vol       <- sum(analysis_mask)

    hdr          <- niftiHeader(mask_bl)
    vox_cm3      <- prod(abs(hdr$pixdim[2:4])) / 1000
    baseline_cm3 <- baseline_volume * vox_cm3
    followup_cm3 <- followup_volume * vox_cm3
    union_cm3    <- union_vol * vox_cm3

    if (sum(analysis_mask) == 0) {
      cat("⚠  Tumour mask is empty.\n")
      if (save_tdp)
        RNifti::writeNifti(array(0, dim = dim(template)), file = tdp_path, template = template)
      write.csv(data.frame(
        patient_id = pid, baseline_date = bl, followup_date = fu,
        note = "Tumor mask was empty",
        baseline_tumor_volume = baseline_volume, followup_tumor_volume = followup_volume,
        union_vol = union_vol,
        baseline_cm3 = baseline_cm3, followup_cm3 = followup_cm3, union_cm3 = union_cm3
      ), file.path(out_stats, glue("{pid}_{bl}_{fu}_summary.csv")), row.names = FALSE)
      next
    }

    # Axis reorder if needed
    if (!all(dim(Pmap) == dim(analysis_mask))) {
      Pmap_t      <- aperm(Pmap,      c(3, 2, 1))
      Residuals_t <- aperm(Residuals, c(3, 2, 1))
      if (all(dim(Pmap_t) == dim(analysis_mask))) {
        Pmap <- Pmap_t; Residuals <- Residuals_t
        cat("ℹ  Reordered p-value map axes.\n")
      } else {
        cat("❌ Axis reorder failed. Skipping.\n")
        next
      }
    }

    tdp_map <- array(0, dim = dim(Pmap))

    success <- try({
      # `alpha` here is ARIbrain's own argument name for the cluster-forming
      # significance level, which the manuscript denotes tau.
      aricluster    <- ARIBrainCluster(Pmap, analysis_mask, conn = connectivity, alpha = tau)
      tdpclusters   <- TDPQuery(aricluster, tdp_threshold)
      cluster_voxels  <- slot(tdpclusters, "clusterlist")
      cluster_summary <- as.data.frame(summary(tdpclusters))
      tdp_values      <- cluster_summary[, "TDP(lower)"]

      mean_residuals <- sapply(cluster_voxels, function(vox)
        mean(Residuals[aricluster@indexp[vox + 1]])
      )

      cluster_summary$mean_residual         <- mean_residuals
      cluster_summary$direction              <- ifelse(mean_residuals > 0, "progression", "response")
      cluster_summary$baseline_tumor_volume  <- baseline_volume
      cluster_summary$followup_tumor_volume  <- followup_volume
      cluster_summary$union_vol              <- union_vol
      cluster_summary$baseline_cm3           <- baseline_cm3
      cluster_summary$followup_cm3           <- followup_cm3
      cluster_summary$union_cm3              <- union_cm3

      for (j in seq_along(cluster_voxels))
        tdp_map[aricluster@indexp[cluster_voxels[[j]] + 1]] <- tdp_values[j]

      if (save_tdp)
        RNifti::writeNifti(tdp_map, file = tdp_path, template = template)

      write.csv(cluster_summary,
                file.path(out_stats, glue("{pid}_{bl}_{fu}_summary.csv")),
                row.names = FALSE)
    }, silent = TRUE)

    if (inherits(success, "try-error")) {
      msg <- conditionMessage(attr(success, "condition"))
      cat(glue("❌ Clustering failed: {msg}\n"))

      if (grepl("TDP bound is zero", msg, ignore.case = TRUE)) {
        cat("   ↪ No significant clusters. Saving zero-TDP summary.\n")
        if (save_tdp)
          RNifti::writeNifti(tdp_map, file = tdp_path, template = template)
        write.csv(data.frame(
          patient_id = pid, baseline_date = bl, followup_date = fu,
          note = "No significant clusters; TDP bound was zero",
          baseline_tumor_volume = baseline_volume, followup_tumor_volume = followup_volume,
          union_vol = union_vol,
          baseline_cm3 = baseline_cm3, followup_cm3 = followup_cm3, union_cm3 = union_cm3
        ), file.path(out_stats, glue("{pid}_{bl}_{fu}_summary.csv")), row.names = FALSE)
      }
    } else {
      cat(glue("✅ Done: {pid}_{bl}_{fu}\n"))
    }
  }
}

compute_tdp(
  scan_csv_path = opts$scan_pairs_csv,
  output_dir    = opts$output_dir,
  tdp_threshold = opts$tdp_threshold,
  tau           = opts$tau,
  connectivity  = opts$connectivity,
  save_tdp      = opts$save_tdp
)
