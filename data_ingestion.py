import json
import logging
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

import pandas as pd

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class DataIngestor(ABC):
    """
    Abstract base class for all data ingestors.
    Every concrete ingestor must implement ingest() and save().
    """

    @abstractmethod
    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        """
        Read data from file_path and return {filename_key: DataFrame}.

        Parameters:
        file_path (Path): Path to the source file.

        Returns:
        Dict[str, pd.DataFrame]: One DataFrame per logical file/sheet found.

        Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is wrong for this ingestor.
        """
        pass

    @abstractmethod
    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        """
        Persist DataFrames to output_dir.

        Parameters:
        dataframes (Dict[str, pd.DataFrame]): Mapping returned by ingest().
        output_dir (Path): Directory where files will be written.
        """
        pass

    @staticmethod
    def _ensure_file_exists(file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

    @staticmethod
    def _ensure_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# CSV Ingestor
# ---------------------------------------------------------------------------

class CSVDataIngestor(DataIngestor):
    """Ingestor for plain CSV files."""

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading CSV file: {file_path}")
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
# Excel Ingestor
# ---------------------------------------------------------------------------

class ExcelDataIngestor(DataIngestor):
    """
    Ingestor for Excel files (.xlsx / .xls).
    Reads every sheet and returns one DataFrame per sheet.
    """

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading Excel file: {file_path}")
            sheets: Dict[str, pd.DataFrame] = pd.read_excel(file_path, sheet_name=None)
            result = {}
            for sheet_name, df in sheets.items():
                key = f"{file_path.stem}__{sheet_name}{file_path.suffix}"
                result[key] = df
                logging.info(f"  Sheet '{sheet_name}' loaded — shape: {df.shape}")
            return result
        except Exception as e:
            logging.error(f"Failed to read Excel '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            stem = Path(name).stem.split("__")[0]
            out = output_dir / f"{stem}.xlsx"
            try:
                df.to_excel(out, index=False)
                logging.info(f"Saved Excel → {out}")
            except Exception as e:
                logging.error(f"Failed to save Excel '{out}': {e}")
                raise


# ---------------------------------------------------------------------------
# JSON Ingestor
# ---------------------------------------------------------------------------

class JSONDataIngestor(DataIngestor):
    """Ingestor for JSON files (array-of-records or nested objects)."""

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        try:
            logging.info(f"Reading JSON file: {file_path}")
            with open(file_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            df = pd.json_normalize(raw)
            logging.info(f"JSON loaded — shape: {df.shape}")
            return {file_path.name: df}
        except Exception as e:
            logging.error(f"Failed to read JSON '{file_path}': {e}")
            raise

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            out = output_dir / f"{Path(name).stem}.json"
            try:
                df.to_json(out, orient="records", lines=True)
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
            logging.info(f"Reading Parquet file: {file_path}")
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
# ZIP Ingestor
# ---------------------------------------------------------------------------

class ZipDataIngestor(DataIngestor):
    """
    Ingestor for ZIP archives containing CSV, Excel, JSON, or Parquet files.
    Delegates reading of each extracted file to the appropriate concrete ingestor.

    Parameters:
    extract_dir (Path | None): Where to extract files. Defaults to
        '<zip_stem>_extracted' next to the ZIP file.
    """

    SUPPORTED: Dict[str, type] = {
        ".csv":     CSVDataIngestor,
        ".xlsx":    ExcelDataIngestor,
        ".xls":     ExcelDataIngestor,
        ".json":    JSONDataIngestor,
        ".parquet": ParquetDataIngestor,
    }

    def __init__(self, extract_dir: Path = None):
        self.extract_dir = extract_dir

    def ingest(self, file_path: Path) -> Dict[str, pd.DataFrame]:
        self._ensure_file_exists(file_path)
        if file_path.suffix.lower() != ".zip":
            raise ValueError(f"Expected a .zip file, got: {file_path.suffix}")

        extract_to = self.extract_dir or (file_path.parent / f"{file_path.stem}_extracted")
        self._ensure_dir(extract_to)

        logging.info(f"Extracting '{file_path}' → '{extract_to}'")
        with zipfile.ZipFile(file_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                dest = extract_to / Path(member).name
                with zf.open(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
        logging.info("Extraction complete.")

        extracted_files = [f for f in extract_to.iterdir() if f.is_file()]
        if not extracted_files:
            raise FileNotFoundError(f"No files found after extracting '{file_path}'.")

        dataframes: Dict[str, pd.DataFrame] = {}
        errors = []

        for f in extracted_files:
            ext = f.suffix.lower()
            ingestor_class = self.SUPPORTED.get(ext)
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
            detail = "; ".join(f"{n}: {e}" for n, e in errors) if errors else "no supported files"
            raise FileNotFoundError(
                f"No DataFrames loaded from '{file_path}'. Detail: {detail}"
            )

        logging.info(f"ZIP ingest complete — {len(dataframes)} DataFrame(s) loaded.")
        return dataframes

    def save(self, dataframes: Dict[str, pd.DataFrame], output_dir: Path) -> None:
        self._ensure_dir(output_dir)
        for name, df in dataframes.items():
            ext = Path(name).suffix.lower()
            ingestor_class = self.SUPPORTED.get(ext)
            if ingestor_class is None:
                logging.warning(f"Cannot save '{name}' — unsupported format '{ext}'.")
                continue
            try:
                ingestor_class().save({name: df}, output_dir)
            except Exception as e:
                logging.error(f"Failed to save '{name}': {e}")
                raise


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class DataIngestorFactory:
    """
    Returns the correct DataIngestor for a given file extension.

    Usage:
        ingestor = DataIngestorFactory.get_data_ingestor(".csv")
        ingestor = DataIngestorFactory.from_path(Path("data.csv"))
    """

    _REGISTRY: Dict[str, type] = {
        ".csv":     CSVDataIngestor,
        ".xlsx":    ExcelDataIngestor,
        ".xls":     ExcelDataIngestor,
        ".json":    JSONDataIngestor,
        ".parquet": ParquetDataIngestor,
        ".zip":     ZipDataIngestor,
    }

    @staticmethod
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        """
        Parameters:
        file_extension (str): With or without leading dot — '.csv' or 'csv' both work.

        Raises:
        ValueError: If no ingestor is registered for the extension.
        """
        ext = file_extension.strip().lower()
        if not ext.startswith("."):
            ext = f".{ext}"
        ingestor_class = DataIngestorFactory._REGISTRY.get(ext)
        if ingestor_class is None:
            supported = ", ".join(sorted(DataIngestorFactory._REGISTRY.keys()))
            raise ValueError(
                f"No ingestor for '{ext}'. Supported: {supported}"
            )
        return ingestor_class()

    @staticmethod
    def from_path(file_path: Path) -> DataIngestor:
        """Infer the ingestor directly from a file path."""
        return DataIngestorFactory.get_data_ingestor(file_path.suffix)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    from pathlib import Path

    file_path = Path("your_data.csv")
    output_dir = Path("output")

    ingestor = DataIngestorFactory.from_path(file_path)

    try:
        dataframes = ingestor.ingest(file_path)
        for name, df in dataframes.items():
            print(f"{name}: {df.shape}")
            print(df.head())
        ingestor.save(dataframes, output_dir)
    except Exception as e:
        logging.error(f"An error occurred: {e}")
    """
    pass
