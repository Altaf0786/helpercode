import json
import logging
import tempfile
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class DataIngestor(ABC):
    """
    Abstract base class for all data ingestors.

    Every concrete ingestor must implement:
    - ingest(file_path)           — read data → {key: DataFrame}
    - save(dataframes, output_dir) — persist DataFrames to disk
    """

    @abstractmethod
    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        """
        Read data from file_path and return {filename_key: DataFrame}.

        Parameters
        ----------
        file_path : Path to the source file.

        Returns
        -------
        Dict[str, pd.DataFrame]: One DataFrame per logical file / sheet found.

        Raises
        ------
        FileNotFoundError : If the file does not exist.
        ValueError        : If the file format is wrong for this ingestor.
        """
        pass

    @abstractmethod
    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Persist DataFrames to output_dir.

        Parameters
        ----------
        dataframes : Mapping returned by ingest().
        output_dir : Directory where files will be written.
        """
        pass

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_file_exists(file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

    @staticmethod
    def _ensure_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# ---------------------------------------------------------------------------
# CSV Ingestor
# ---------------------------------------------------------------------------

class CSVDataIngestor(DataIngestor):
    """Ingestor for plain CSV files."""

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading CSV: {file_path}")
            df = pd.read_csv(file_path)
            logging.info(f"CSV loaded — shape: {df.shape}")
            return {file_path.name: df}
        except Exception as e:
            logging.error(f"Failed to read CSV '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            out = output_dir / name
            try:
                df.to_csv(out, index=False)
                logging.info(f"Saved CSV → {out}")
            except Exception as e:
                logging.error(f"Failed to save CSV '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# TSV Ingestor
# ---------------------------------------------------------------------------

class TSVDataIngestor(DataIngestor):
    """Ingestor for tab-separated value (TSV) files."""

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading TSV: {file_path}")
            df = pd.read_csv(file_path, sep="\t")
            logging.info(f"TSV loaded — shape: {df.shape}")
            return {file_path.name: df}
        except Exception as e:
            logging.error(f"Failed to read TSV '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            stem = Path(name).stem
            out  = output_dir / f"{stem}.tsv"
            try:
                df.to_csv(out, sep="\t", index=False)
                logging.info(f"Saved TSV → {out}")
            except Exception as e:
                logging.error(f"Failed to save TSV '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# Excel Ingestor
# ---------------------------------------------------------------------------

class ExcelDataIngestor(DataIngestor):
    """
    Ingestor for Excel files (.xlsx / .xls).

    - ingest : reads every sheet → one DataFrame per sheet.
    - save   : writes all DataFrames back into a single multi-sheet workbook
               (requires openpyxl: pip install openpyxl).
    """

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading Excel: {file_path}")
            sheets: Dict[str, pd.DataFrame] = pd.read_excel(file_path, sheet_name=None)
            result: Dict[str, pd.DataFrame] = {}
            for sheet_name, df in sheets.items():
                # Key format: "<stem>__<sheet><ext>"  e.g. "data__Sheet1.xlsx"
                key = f"{file_path.stem}__{sheet_name}{file_path.suffix}"
                result[key] = df
                logging.info(f"  Sheet '{sheet_name}' — shape: {df.shape}")
            return result
        except Exception as e:
            logging.error(f"Failed to read Excel '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Write all DataFrames into one multi-sheet workbook.

        The output filename is derived from the common stem shared by all keys
        (e.g. all keys starting with "data__" → data.xlsx).
        If multiple distinct stems are present each gets its own workbook.
        """
        self._ensure_dir(output_dir)

        # Group keys by their stem so sheets belonging to the same original
        # file land in the same output workbook.
        groups: Dict[str, Dict[str, pd.DataFrame]] = {}
        for key, df in dataframes.items():
            parts    = Path(key).stem.split("__", 1)
            stem     = parts[0]
            sheet    = parts[1] if len(parts) > 1 else key
            groups.setdefault(stem, {})[sheet] = df

        for stem, sheets in groups.items():
            out = output_dir / f"{stem}.xlsx"
            try:
                with pd.ExcelWriter(out, engine="openpyxl") as writer:
                    for sheet_name, df in sheets.items():
                        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
                logging.info(f"Saved Excel workbook → {out}  ({len(sheets)} sheet(s))")
            except Exception as e:
                logging.error(f"Failed to save Excel '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# JSON Ingestor
# ---------------------------------------------------------------------------

class JSONDataIngestor(DataIngestor):
    """
    Ingestor for JSON files.

    Supports:
    - Array-of-records  : [{"a":1}, {"a":2}]
    - Nested objects    : flattened via pd.json_normalize
    - JSON Lines (.jsonl): one JSON object per line

    save() writes standard JSON (array-of-records), consistent with ingest().
    """

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading JSON: {file_path}")
            # Support both standard JSON and JSON Lines
            if file_path.suffix.lower() == ".jsonl":
                df = pd.read_json(file_path, lines=True)
            else:
                with open(file_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                df = pd.json_normalize(raw)
            logging.info(f"JSON loaded — shape: {df.shape}")
            return {file_path.name: df}
        except Exception as e:
            logging.error(f"Failed to read JSON '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Save as standard JSON array-of-records (consistent with ingest).
        Use orient='records' without lines=True so the file round-trips correctly.
        """
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            out = output_dir / f"{Path(name).stem}.json"
            try:
                # orient='records' + indent for human-readable standard JSON
                df.to_json(out, orient="records", indent=2, force_ascii=False)
                logging.info(f"Saved JSON → {out}")
            except Exception as e:
                logging.error(f"Failed to save JSON '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# Parquet Ingestor
# ---------------------------------------------------------------------------

class ParquetDataIngestor(DataIngestor):
    """
    Ingestor for Apache Parquet files.
    Preserves dtypes exactly — the standard columnar format for ML pipelines.

    Requires: pip install pyarrow
    """

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading Parquet: {file_path}")
            df = pd.read_parquet(file_path)
            logging.info(f"Parquet loaded — shape: {df.shape}")
            return {file_path.name: df}
        except Exception as e:
            logging.error(f"Failed to read Parquet '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            out = output_dir / f"{Path(name).stem}.parquet"
            try:
                df.to_parquet(out, index=False)
                logging.info(f"Saved Parquet → {out}")
            except Exception as e:
                logging.error(f"Failed to save Parquet '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# Single registry — used by both ZipDataIngestor and DataIngestorFactory
# ---------------------------------------------------------------------------

_EXTENSION_REGISTRY: Dict[str, type] = {
    ".csv":     CSVDataIngestor,
    ".tsv":     TSVDataIngestor,
    ".xlsx":    ExcelDataIngestor,
    ".xls":     ExcelDataIngestor,
    ".json":    JSONDataIngestor,
    ".jsonl":   JSONDataIngestor,
    ".parquet": ParquetDataIngestor,
}


# ---------------------------------------------------------------------------
# ZIP Ingestor
# ---------------------------------------------------------------------------

class ZipDataIngestor(DataIngestor):
    """
    Ingestor for ZIP archives containing CSV, TSV, Excel, JSON, or Parquet files.
    Delegates reading of each extracted file to the appropriate concrete ingestor.

    Parameters
    ----------
    extract_dir : Where to extract files.
                  Defaults to '<zip_stem>_extracted' next to the ZIP file.

    Notes
    -----
    Files inside the ZIP are extracted preserving their names. If two files
    share the same name (from different subdirectories), a numeric suffix is
    appended to prevent silent overwrites.
    """

    def __init__(self, extract_dir: Optional[Path] = None):
        self.extract_dir = extract_dir

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        if file_path.suffix.lower() != ".zip":
            raise ValueError(f"Expected a .zip file, got: '{file_path.suffix}'")

        extract_to = self.extract_dir or (
            file_path.parent / f"{file_path.stem}_extracted"
        )
        self._ensure_dir(extract_to)

        logging.info(f"Extracting '{file_path}' → '{extract_to}'")
        with zipfile.ZipFile(file_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue  # skip directories
                base_name = Path(member).name
                dest      = extract_to / base_name

                # Prevent silent overwrite when two members share the same basename
                if dest.exists():
                    counter = 1
                    while dest.exists():
                        dest = extract_to / f"{dest.stem}_{counter}{dest.suffix}"
                        counter += 1
                    logging.warning(
                        f"Name collision for '{base_name}' — writing as '{dest.name}'."
                    )

                with zf.open(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())

        logging.info("Extraction complete.")

        extracted_files = [f for f in extract_to.iterdir() if f.is_file()]
        if not extracted_files:
            raise FileNotFoundError(
                f"No files found after extracting '{file_path}'."
            )

        dataframes: Dict[str, pd.DataFrame] = {}
        errors = []

        for f in extracted_files:
            ingestor_class = _EXTENSION_REGISTRY.get(f.suffix.lower())
            if ingestor_class is None:
                logging.warning(f"Skipping unsupported file: {f.name}")
                continue
            try:
                dfs = ingestor_class().ingest(f)
                dataframes.update(dfs)
            except Exception as e:
                logging.error(f"Failed to read '{f.name}': {e}")
                errors.append((f.name, str(e)))

        if not dataframes:
            detail = (
                "; ".join(f"{n}: {e}" for n, e in errors)
                if errors
                else "no supported files found"
            )
            raise FileNotFoundError(
                f"No DataFrames loaded from '{file_path}'. Detail: {detail}"
            )

        logging.info(
            f"ZIP ingest complete — {len(dataframes)} DataFrame(s) loaded."
        )
        return dataframes

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            ext = Path(name).suffix.lower()
            ingestor_class = _EXTENSION_REGISTRY.get(ext)
            if ingestor_class is None:
                logging.warning(
                    f"Cannot save '{name}' — unsupported format '{ext}'."
                )
                continue
            try:
                ingestor_class().save({name: df}, output_dir)
            except Exception as e:
                logging.error(f"Failed to save '{name}': {e}")
                raise


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------

def _download_s3_file(s3_uri: str, download_dir: Optional[Path] = None) -> Path:
    """
    Download an object from an s3:// URI to a local file and return its path.

    Credentials are taken from the environment (AWS_* variables, shared
    credentials file, or an .env file when python-dotenv is installed) —
    nothing is ever hardcoded here.
    """
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError as e:
        raise ImportError(
            "boto3 is required for S3 ingestion — install it with `pip install boto3`"
        ) from e

    # Best-effort: load AWS_* variables from a local .env if dotenv is present.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    without_scheme = s3_uri[len("s3://"):]
    bucket, _, key = without_scheme.partition("/")
    if not bucket or not key:
        raise ValueError(
            f"Invalid S3 URI: '{s3_uri}' — expected 's3://<bucket>/<key>'"
        )

    dest_dir = Path(download_dir) if download_dir else Path(tempfile.gettempdir()) / "s3_ingest"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(key).name

    logging.info(f"Downloading s3://{bucket}/{key} → {dest}")
    try:
        boto3.client("s3").download_file(bucket, key, str(dest))
    except (ClientError, BotoCoreError) as e:
        raise RuntimeError(f"Failed to download '{s3_uri}': {e}") from e

    return dest


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class DataIngestorFactory:
    """
    Returns the correct DataIngestor for a given file extension or path.

    Usage
    -----
    ingestor, path = DataIngestorFactory.from_path(Path("data/train.parquet"))
    ingestor, path = DataIngestorFactory.from_path("s3://bucket/data/train.csv")

    For ZIP files with a custom extract directory:
    ingestor, path = DataIngestorFactory.from_path(Path("a.zip"), extract_dir=Path("/tmp/unzipped"))
    """

    @staticmethod
    def get_data_ingestor(
        file_extension: str,
        extract_dir: Optional[Path] = None,
    ) -> DataIngestor:
        """
        Parameters
        ----------
        file_extension : With or without leading dot — '.csv' or 'csv' both work.
        extract_dir    : Only used for ZIP ingestors.

        Raises
        ------
        ValueError : If no ingestor is registered for the extension.
        """
        ext = file_extension.strip().lower()
        if not ext.startswith("."):
            ext = f".{ext}"

        # .zip is not in _EXTENSION_REGISTRY — handle it first
        if ext == ".zip":
            return ZipDataIngestor(extract_dir=extract_dir)

        ingestor_class = _EXTENSION_REGISTRY.get(ext)

        if ingestor_class is None:
            supported = ", ".join(sorted(_EXTENSION_REGISTRY.keys()) + [".zip"])
            raise ValueError(
                f"No ingestor for '{ext}'. Supported formats: {supported}"
            )

        return ingestor_class()

    @staticmethod
    def from_path(
        file_path: Union[str, Path],
        extract_dir: Optional[Path] = None,
        download_dir: Optional[Path] = None,
    ) -> Tuple[DataIngestor, Path]:
        """
        Infer the correct ingestor from a local path or an s3:// URI.

        For s3:// URIs the file is first downloaded locally (boto3), then the
        matching ingestor is returned alongside the local file path.

        Returns
        -------
        (DataIngestor, Path): the ingestor for the file type and the local
        path to ingest from.
        """
        if isinstance(file_path, str) and file_path.lower().startswith("s3://"):
            local_path = _download_s3_file(file_path, download_dir)
        else:
            local_path = Path(file_path)

        ingestor = DataIngestorFactory.get_data_ingestor(
            local_path.suffix, extract_dir=extract_dir
        )
        return ingestor, local_path

    @staticmethod
    def supported_formats() -> list:
        """Return a sorted list of all supported file extensions."""
        return sorted(list(_EXTENSION_REGISTRY.keys()) + [".zip"])


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from pathlib import Path

    file_path  = Path("your_data.csv")
    output_dir = Path("output")

    # Auto-detect ingestor from file extension (local path or s3:// URI)
    ingestor, local_path = DataIngestorFactory.from_path(file_path)

    try:
        dataframes = ingestor.ingest(local_path)
        for name, df in dataframes.items():
            print(f"{name}: {df.shape}")
            print(df.head())
        ingestor.save(dataframes, output_dir)
    except Exception as e:
        logging.error(f"Error: {e}")

    # ZIP example with custom extract directory
    zip_path   = Path("archive.zip")
    ingestor, _ = DataIngestorFactory.from_path(zip_path, extract_dir=Path("/tmp/unzipped"))
    dataframes = ingestor.ingest(zip_path)

    # Check supported formats
    print(DataIngestorFactory.supported_formats())
    """
    pass
