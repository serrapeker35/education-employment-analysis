
from pathlib import Path
from contextlib import redirect_stdout
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "processed_data"


def prepare_d1():
    # Önce geniş tablodaki gerçek kayıtları say. Başlıkları gözlem olarak sayma.
    data = Path(__file__).resolve().parent / 'data'
    a = pd.read_excel(data/'D1.xlsx', header=None)
    b = pd.read_csv(data/'D2_national_labour.csv',sep=';', encoding='utf-8-sig')
    c = pd.read_excel(data/'D3_regional_labour.xls', header=None)
    d = pd.read_excel(data/'D4_provincial_employment.xls', header=None)
    print('Source | raw | detail | kept')
    education = a.iloc[9:]  # Remove the 9 title and header rows.
    print('D1',len(a),len(education),education[1].astype(int).between(2021,2025).sum())
    keep = b.iloc[:,7].str[:4].astype(int).between(2021,2025) & b.iloc[:,4].isin(['İstihdam (Bin Kişi)','İstihdam Oranı (%)'])
    print('D2',len(b),len(b),keep.sum())
    regions = c.iloc[5:167,0].astype(str).str.strip()
    years = pd.to_numeric(regions,errors='coerce').ffill()  # Carry down the six year markers.
    mask = regions.str.startswith('TR') & regions.str[2:4].str.len().eq(2)
    print('D3',len(c),mask.sum(),(mask & years.between(2021,2025)).sum())
    provinces = d[0].astype(str).str.strip().str.fullmatch('TR[A-Z0-9]{3}')
    print('D4',len(d),provinces.sum(),provinces.sum())

    # Her eğitim grubu için üç sütun var. D1'deki özgün sırayı koruyoruz.
    groups = (['Total', 'Illiterate'] + ['Below High School'] * 4
              + ['Upper Secondary Education'] + ['Higher Education'] * 3 + ['Unknown'])
    parts = []
    for i, group in enumerate(groups):
        for j, gender in enumerate(['Total', 'Male', 'Female']):
            parts.append(pd.DataFrame({
                'Province': education[0].str.strip().str.normalize('NFC'),
                'Year': education[1].astype(int),
                'Education_Group': group,
                'Gender': gender,
                'Population': education[2 + i*3 + j].astype(int)
            }))
    long = pd.concat(parts, ignore_index=True)
    assert len(long) == 13365
    # D4 il kodunun ilk dört karakteri NUTS-2 bölgesini verir.
    mapping = pd.DataFrame({
        'Province': d.loc[provinces, 1].str.strip().str.normalize('NFC'),
        'NUTS2': d.loc[provinces, 0].str.strip().str[:4]
    })
    long = long.merge(mapping, on='Province', how='left', validate='many_to_one')
    assert long.NUTS2.notna().all() and long.NUTS2.nunique() == 26
    for geo, level, size in [('Province','provincial',6075), ('NUTS2','regional',1950)]:
        # Bölge oranlarını almadan önce kişi sayılarını topla.
        keys = [geo, 'Year', 'Gender']
        counts = long.groupby(keys + ['Education_Group'], as_index=False).Population.sum()
        total = counts.Education_Group == 'Total'
        totals = counts.loc[total, keys + ['Population']].rename(columns={'Population':'Total_Population'})
        result = counts.loc[~total].merge(totals, on=keys, validate='many_to_one')
        result['Education_Share'] = 100 * result.Population / result.Total_Population
        order = [geo, 'Year', 'Education_Group', 'Gender']
        result = result[order + ['Population','Total_Population','Education_Share']].sort_values(order)
        assert len(result) == size and not result.duplicated(order).any()
        assert (result.groupby(keys).Education_Share.sum().sub(100).abs() < 1e-7).all()
        result.to_csv(OUT / f'D1_education_{level}.csv', index=False)


def prepare_d2():
    # DATA LOADING

    df_national = pd.read_csv(
        ROOT / "data/D2_national_labour.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        header=0
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 2000)

    # INITIAL DATA INSPECTION

    print("\nFirst 15 rows:")
    print(df_national.head(15))

    print("\nDataset dimensions:")
    print(df_national.shape)

    print("\nLast 10 rows:")
    print(df_national.tail(10))

    print("\nData types:")
    print(df_national.dtypes)

    print("\nMissing values per column:")
    print(df_national.isnull().sum())

    # DATA CLEANING AND VARIABLE STANDARDIZATION

    df_national_clean = df_national.copy()

    # Remove completely empty columns

    df_national_clean = df_national_clean.dropna(
        axis=1,
        how="all"
    )

    print("\nDataset dimensions after removing empty columns:")
    print(df_national_clean.shape)

    print("\nOriginal column names:")
    print(df_national_clean.columns.tolist())

    # Standardize column names

    df_national_clean.columns = [
        "Country",
        "Age_Group",
        "Frequency",
        "Measurement_Type",
        "Indicator",
        "Education",
        "Gender",
        "Period",
        "Value"
    ]

    # Remove unnecessary whitespace

    for column in df_national_clean.columns:
        if column != "Value":
            df_national_clean[column] = (
                df_national_clean[column]
                .astype("string")
                .str.strip()
            )

    # Convert observation values to numeric format

    df_national_clean["Value"] = pd.to_numeric(
        df_national_clean["Value"]
        .astype("string")
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="raise"
    )

    print("\nCleaned dataset:")
    print(df_national_clean.head(10))

    print("\nUpdated data types:")
    print(df_national_clean.dtypes)

    print("\nMissing values:")
    print(df_national_clean.isnull().sum())

    print("\nDuplicate rows:")
    print(df_national_clean.duplicated().sum())

    # CATEGORICAL VARIABLE INSPECTION

    categorical_columns = [
        "Country",
        "Age_Group",
        "Frequency",
        "Measurement_Type",
        "Indicator",
        "Education",
        "Gender",
        "Period"
    ]

    for column in categorical_columns:

        print(f"\nUnique values in {column}:")
        print(df_national_clean[column].unique())

        print(f"Number of unique values in {column}:")
        print(df_national_clean[column].nunique())

    # YEAR AND QUARTER EXTRACTION

    df_national_clean["Year"] = (
        df_national_clean["Period"]
        .str[:4]
        .astype(int)
    )

    df_national_clean["Quarter"] = (
        df_national_clean["Period"]
        .str[-1]
        .astype(int)
    )

    print("\nExtracted year and quarter:")
    print(
        df_national_clean[
            ["Period", "Year", "Quarter"]
        ].head(10)
    )

    print("\nUnique years:")
    print(sorted(df_national_clean["Year"].unique()))

    print("\nUnique quarters:")
    print(sorted(df_national_clean["Quarter"].unique()))

    # DATA SELECTION AND FILTERING

    df_national_filtered = df_national_clean[
        (df_national_clean["Country"] == "Türkiye")
        & (df_national_clean["Age_Group"] == "15+")
        & (df_national_clean["Frequency"] == "Çeyreklik")
        & (df_national_clean["Year"].between(2021, 2025))
        & (df_national_clean["Indicator"].isin([
            "İstihdam (Bin Kişi)",
            "İstihdam Oranı (%)"
        ]))
    ].copy()

    print("\nFiltered dataset:")
    print(df_national_filtered.head(10))

    print("\nFiltered dataset dimensions:")
    print(df_national_filtered.shape)

    print("\nSelected indicators:")
    print(df_national_filtered["Indicator"].unique())

    print("\nSelected years:")
    print(sorted(df_national_filtered["Year"].unique()))

    print("\nNumber of observations per year:")
    print(
        df_national_filtered["Year"]
        .value_counts()
        .sort_index()
    )

    # FILTERING VALIDATION

    print("\nMissing values:")
    print(df_national_filtered.isnull().sum())

    print("\nDuplicate observations:")
    print(
        df_national_filtered.duplicated(
            subset=[
                "Year",
                "Quarter",
                "Education",
                "Gender",
                "Indicator"
            ]
        ).sum()
    )

    quarter_counts = df_national_filtered.groupby(
        ["Year", "Education", "Gender", "Indicator"]
    )["Quarter"].nunique()

    print("\nIncomplete quarterly groups:")
    print((quarter_counts != 4).sum())

    print("\nNumber of quarterly groups:")
    print(len(quarter_counts))

    # INDICATOR RESTRUCTURING

    df_national_wide = (
        df_national_filtered.pivot(
            index=[
                "Year",
                "Quarter",
                "Education",
                "Gender"
            ],
            columns="Indicator",
            values="Value"
        )
        .reset_index()
    )

    df_national_wide.columns.name = None

    df_national_wide = df_national_wide.rename(
        columns={
            "İstihdam (Bin Kişi)": "Employment_Thousands",
            "İstihdam Oranı (%)": "Employment_Rate"
        }
    )

    print("\nRestructured national dataset:")
    print(df_national_wide.head(15))

    print("\nDataset dimensions:")
    print(df_national_wide.shape)

    print("\nMissing values:")
    print(df_national_wide.isnull().sum())

    # EMPLOYMENT DATA VALIDATION

    print("\nNegative employment counts:")
    print(
        (df_national_wide["Employment_Thousands"] < 0).sum()
    )

    print("\nInvalid employment rates:")
    print((
        (df_national_wide["Employment_Rate"] < 0)
        | (df_national_wide["Employment_Rate"] > 100)
    ).sum())

    print("\nZero employment rates:")
    print(
        (df_national_wide["Employment_Rate"] == 0).sum()
    )

    print("\nMinimum employment rate:")
    print(df_national_wide["Employment_Rate"].min())

    print("\nMaximum employment rate:")
    print(df_national_wide["Employment_Rate"].max())

    print("\nDuplicate observations:")
    print(
        df_national_wide.duplicated(
            subset=[
                "Year",
                "Quarter",
                "Education",
                "Gender"
            ]
        ).sum()
    )

    # POPULATION ESTIMATION

    df_national_wide["Estimated_Population_Thousands"] = (
        df_national_wide["Employment_Thousands"] * 100
        / df_national_wide["Employment_Rate"]
    )

    print("\nEstimated population:")
    print(df_national_wide.head(15))

    print("\nDataset dimensions:")
    print(df_national_wide.shape)

    print("\nInvalid population estimates:")
    print(
        (df_national_wide["Estimated_Population_Thousands"] <= 0).sum()
    )

    print("\nMissing population estimates:")
    print(
        df_national_wide["Estimated_Population_Thousands"].isnull().sum()
    )

    # EDUCATIONAL CATEGORY HARMONIZATION

    education_mapping = {
        "Okuma yazma bilmeyen": "Illiterate",
        "Lise altı eğitimliler": "Below High School",
        "Lise": "Upper Secondary Education",
        "Mesleki veya teknik lise": "Upper Secondary Education",
        "Yükseköğretim": "Higher Education"
    }

    df_national_wide["Education_Harmonized"] = (
        df_national_wide["Education"].map(education_mapping)
    )

    print("\nHarmonized education categories:")
    print(df_national_wide["Education_Harmonized"].unique())

    print("\nUnmapped education categories:")
    print(df_national_wide["Education_Harmonized"].isnull().sum())

    # GENDER STANDARDIZATION

    gender_mapping = {
        "Toplam": "Total",
        "Erkek": "Male",
        "Kadın": "Female"
    }

    df_national_wide["Gender"] = (
        df_national_wide["Gender"].map(gender_mapping)
    )

    print("\nStandardized gender categories:")
    print(df_national_wide["Gender"].unique())

    print("\nUnmapped gender categories:")
    print(df_national_wide["Gender"].isnull().sum())

    # CATEGORY AGGREGATION

    df_national_harmonized = (
        df_national_wide.groupby(
            ["Year", "Quarter", "Education_Harmonized", "Gender"],
            as_index=False
        )
        .agg({
            "Employment_Thousands": "sum",
            "Estimated_Population_Thousands": "sum",
            "Employment_Rate": "first"
        })
    )

    # Recalculate the combined employment rate

    mask = (
        df_national_harmonized["Education_Harmonized"]
        == "Upper Secondary Education"
    )

    df_national_harmonized.loc[mask, "Employment_Rate"] = (
        df_national_harmonized.loc[mask, "Employment_Thousands"]
        / df_national_harmonized.loc[mask, "Estimated_Population_Thousands"]
        * 100
    )

    df_national_harmonized = df_national_harmonized.rename(
        columns={"Education_Harmonized": "Education"}
    )

    print("\nHarmonized national dataset:")
    print(df_national_harmonized.head(15))

    print("\nDataset dimensions:")
    print(df_national_harmonized.shape)

    print("\nMissing values:")
    print(df_national_harmonized.isnull().sum())

    print("\nObservations per education category:")
    print(df_national_harmonized["Education"].value_counts())

    # QUARTERLY COMPLETENESS VALIDATION

    quarterly_counts = df_national_harmonized.groupby(
        ["Year", "Education", "Gender"]
    )["Quarter"].nunique()

    print("\nNumber of annual groups:")
    print(len(quarterly_counts))

    print("\nIncomplete annual groups:")
    print((quarterly_counts != 4).sum())

    assert (quarterly_counts == 4).all()

    assert not df_national_harmonized.duplicated(
        subset=["Year", "Quarter", "Education", "Gender"]
    ).any()

    # TEMPORAL HARMONIZATION

    df_national_annual = (
        df_national_harmonized.groupby(
            ["Year", "Education", "Gender"],
            as_index=False
        )
        .agg({
            "Employment_Thousands": "mean",
            "Estimated_Population_Thousands": "mean",
            "Employment_Rate": "mean"
        })
    )

    print("\nAnnual national employment dataset:")
    print(df_national_annual.head(20))

    print("\nAnnual dataset dimensions:")
    print(df_national_annual.shape)

    print("\nObservations per year:")
    print(df_national_annual["Year"].value_counts().sort_index())

    # FINAL NATIONAL DATA VALIDATION

    print("\nMissing values:")
    print(df_national_annual.isnull().sum())

    print("\nDuplicate observations:")
    print(df_national_annual.duplicated(
        subset=["Year", "Education", "Gender"]
    ).sum())

    print("\nInvalid employment rates:")
    print((
        (df_national_annual["Employment_Rate"] < 0)
        | (df_national_annual["Employment_Rate"] > 100)
    ).sum())

    print("\nInvalid population estimates:")
    print((
        df_national_annual["Estimated_Population_Thousands"] <= 0
    ).sum())

    print("\nUnique years:")
    print(sorted(df_national_annual["Year"].unique()))

    print("\nUnique education categories:")
    print(df_national_annual["Education"].unique())

    print("\nUnique gender categories:")
    print(df_national_annual["Gender"].unique())

    print("\nFinal national dataset dimensions:")
    print(df_national_annual.shape)

    # EXPORT PROCESSED NATIONAL DATASET



    output_directory = OUT
    output_directory.mkdir(exist_ok=True)

    df_national_annual.to_csv(
        output_directory / "D2_national_labour.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nNational labour dataset exported successfully!")

    print("\nExported file:")
    print("processed_data/D2_national_labour.csv")


def prepare_d3():
    # DATA LOADING

    file_path = ROOT / "data/D3_regional_labour.xls"

    df_regional = pd.read_excel(file_path, header=None)

    # INITIAL DATA INSPECTION

    print("\nDataset dimensions:")
    print(df_regional.shape)

    print("\nFirst 15 rows:")
    print(df_regional.head(15).to_string())

    print("\nLast 10 rows:")
    print(df_regional.tail(10).to_string())

    print("\nData types:")
    print(df_regional.dtypes)

    print("\nMissing values per column:")
    print(df_regional.isnull().sum())

    # DATA CLEANING

    df_regional_clean = df_regional.copy()

    # Remove metadata and footer rows
    df_regional_clean = df_regional_clean.iloc[5:167].copy()

    # Remove entirely empty columns
    df_regional_clean = df_regional_clean.dropna(
        axis=1,
        how="all"
    )

    # Reset row index
    df_regional_clean = df_regional_clean.reset_index(drop=True)

    print("\nCleaned dataset dimensions:")
    print(df_regional_clean.shape)

    print("\nFirst 10 rows:")
    print(df_regional_clean.head(10).to_string())

    print("\nRemaining columns:")
    print(df_regional_clean.columns.tolist())

    print("\nMissing values:")
    print(df_regional_clean.isnull().sum())

    # GENDER BLOCK SEPARATION

    df_total = df_regional_clean.loc[:, 0:8].copy()

    df_male = df_regional_clean.loc[:, 10:18].copy()

    df_female = df_regional_clean.loc[:, 20:28].copy()

    print("\nTotal dataset dimensions:")
    print(df_total.shape)

    print("\nMale dataset dimensions:")
    print(df_male.shape)

    print("\nFemale dataset dimensions:")
    print(df_female.shape)

    # VARIABLE STANDARDIZATION

    column_names = [
        "Year_Region",
        "Population_Thousands",
        "Labour_Force_Thousands",
        "Employment_Thousands",
        "Unemployment_Thousands",
        "Not_in_Labour_Force_Thousands",
        "Participation_Rate",
        "Employment_Rate",
        "Unemployment_Rate"
    ]

    df_total.columns = column_names
    df_male.columns = column_names
    df_female.columns = column_names

    # Add gender identifiers

    df_total["Gender"] = "Total"
    df_male["Gender"] = "Male"
    df_female["Gender"] = "Female"

    print("\nTotal dataset:")
    print(df_total.head().to_string())

    print("\nMale dataset:")
    print(df_male.head().to_string())

    print("\nFemale dataset:")
    print(df_female.head().to_string())

    # DATA CONCATENATION

    df_regional_combined = pd.concat(
        [df_total, df_male, df_female],
        ignore_index=True
    )

    print("\nCombined regional dataset:")
    print(df_regional_combined.head(10).to_string())

    print("\nCombined dataset dimensions:")
    print(df_regional_combined.shape)

    print("\nObservations per gender:")
    print(df_regional_combined["Gender"].value_counts())

    print("\nMissing values:")
    print(df_regional_combined.isnull().sum())

    print("\nDuplicate observations:")
    print(df_regional_combined.duplicated().sum())

    # YEAR EXTRACTION

    df_regional_combined["Year_Region"] = (
        df_regional_combined["Year_Region"]
        .astype("string")
        .str.strip()
    )

    df_regional_combined["Year"] = (
        df_regional_combined["Year_Region"]
        .str.extract(r"^(\d{4})$", expand=False)
    )

    # Forward fill within each gender group

    df_regional_combined["Year"] = (
        df_regional_combined.groupby("Gender")["Year"]
        .ffill()
        .astype(int)
    )

    print("\nExtracted years:")
    print(sorted(df_regional_combined["Year"].unique()))

    print("\nObservations per year:")
    print(df_regional_combined["Year"].value_counts().sort_index())

    print("\nDataset after year extraction:")
    print(df_regional_combined[
        ["Year_Region", "Year", "Gender"]
    ].head(30).to_string())

    print("\nMissing year values:")
    print(df_regional_combined["Year"].isnull().sum())

    # GEOGRAPHICAL HARMONIZATION

    df_regional_combined["NUTS2"] = (
        df_regional_combined["Year_Region"]
        .str.extract(r"^(TR[A-Z0-9]{2})\b", expand=False)
    )

    print("\nUnique NUTS2 codes:")
    print(sorted(
        df_regional_combined["NUTS2"].dropna().unique()
    ))

    print("\nNumber of unique NUTS2 regions:")
    print(df_regional_combined["NUTS2"].nunique())

    print("\nMissing NUTS2 codes:")
    print(df_regional_combined["NUTS2"].isnull().sum())

    print("\nDataset after geographical harmonization:")
    print(df_regional_combined[
        ["Year_Region", "Year", "NUTS2", "Gender"]
    ].head(15).to_string())

    # DATA SELECTION AND FILTERING

    # Verify that all non-regional rows are annual headers

    non_regional = df_regional_combined["NUTS2"].isna()

    assert df_regional_combined.loc[
        non_regional, "Year_Region"
    ].str.fullmatch(r"\d{4}").all()

    df_regional_filtered = df_regional_combined[
        (df_regional_combined["Year"].between(2021, 2025))
        & (df_regional_combined["NUTS2"].notna())
    ].copy()

    print("\nFiltered dataset dimensions:")
    print(df_regional_filtered.shape)

    print("\nObservations per year:")
    print(df_regional_filtered["Year"].value_counts().sort_index())

    print("\nObservations per gender:")
    print(df_regional_filtered["Gender"].value_counts())

    print("\nNumber of regions:")
    print(df_regional_filtered["NUTS2"].nunique())

    print("\nMissing values:")
    print(df_regional_filtered.isnull().sum())

    print("\nDuplicate regional observations:")
    print(df_regional_filtered.duplicated(
        subset=["NUTS2", "Year", "Gender"]
    ).sum())

    # NUMERICAL STANDARDIZATION

    numeric_columns = [
        "Population_Thousands",
        "Labour_Force_Thousands",
        "Employment_Thousands",
        "Unemployment_Thousands",
        "Not_in_Labour_Force_Thousands",
        "Participation_Rate",
        "Employment_Rate",
        "Unemployment_Rate"
    ]

    for column in numeric_columns:
        df_regional_filtered[column] = pd.to_numeric(
            df_regional_filtered[column],
            errors="raise"
        )

    print("\nStandardized data types:")
    print(df_regional_filtered.dtypes)

    print("\nDescriptive statistics:")
    print(df_regional_filtered[numeric_columns].describe())

    # VARIABLE SELECTION

    selected_columns = [
        "NUTS2",
        "Year",
        "Gender",
        "Population_Thousands",
        "Employment_Thousands",
        "Employment_Rate"
    ]

    df_regional_final = df_regional_filtered[
        selected_columns
    ].copy()

    df_regional_final = (
        df_regional_final
        .sort_values(["NUTS2", "Year", "Gender"])
        .reset_index(drop=True)
    )

    print("\nFinal regional dataset:")
    print(df_regional_final.head(15).to_string())

    print("\nFinal dataset dimensions:")
    print(df_regional_final.shape)

    print("\nFinal dataset columns:")
    print(df_regional_final.columns.tolist())

    # FINAL DATA VALIDATION

    print("\nMissing values:")
    print(df_regional_final.isnull().sum())

    print("\nDuplicate observations:")
    print(df_regional_final.duplicated(
        subset=["NUTS2", "Year", "Gender"]
    ).sum())

    print("\nNon-positive population counts:")
    print(
        (df_regional_final["Population_Thousands"] <= 0).sum()
    )

    print("\nNegative employment counts:")
    print(
        (df_regional_final["Employment_Thousands"] < 0).sum()
    )

    print("\nEmployment counts exceeding population:")
    print(
        (
            df_regional_final["Employment_Thousands"]
            > df_regional_final["Population_Thousands"]
        ).sum()
    )

    print("\nInvalid employment rates:")
    print(
        (
            (df_regional_final["Employment_Rate"] < 0)
            | (df_regional_final["Employment_Rate"] > 100)
        ).sum()
    )

    print("\nMinimum employment rate:")
    print(df_regional_final["Employment_Rate"].min())

    print("\nMaximum employment rate:")
    print(df_regional_final["Employment_Rate"].max())

    # POPULATION AND EMPLOYMENT CONSISTENCY

    df_consistency = df_regional_final.pivot(
        index=["NUTS2", "Year"],
        columns="Gender",
        values=[
            "Population_Thousands",
            "Employment_Thousands"
        ]
    )

    population_difference = (
        df_consistency["Population_Thousands"]["Male"]
        + df_consistency["Population_Thousands"]["Female"]
        - df_consistency["Population_Thousands"]["Total"]
    ).abs()

    employment_difference = (
        df_consistency["Employment_Thousands"]["Male"]
        + df_consistency["Employment_Thousands"]["Female"]
        - df_consistency["Employment_Thousands"]["Total"]
    ).abs()

    count_tolerance = 1

    print("\nPopulation consistency checks:")
    print(len(population_difference))

    print("\nMaximum population difference:")
    print(population_difference.max())

    print("\nPopulation inconsistencies beyond tolerance:")
    print((population_difference > count_tolerance).sum())

    print("\nEmployment consistency checks:")
    print(len(employment_difference))

    print("\nMaximum employment difference:")
    print(employment_difference.max())

    print("\nEmployment inconsistencies beyond tolerance:")
    print((employment_difference > count_tolerance).sum())

    # EMPLOYMENT RATE CONSISTENCY

    calculated_rate = (
        df_regional_final["Employment_Thousands"]
        / df_regional_final["Population_Thousands"]
        * 100
    )

    rate_difference = (
        calculated_rate
        - df_regional_final["Employment_Rate"]
    ).abs()

    # Rounding-based tolerance for each observation

    rate_tolerance = (
        0.05
        + (50 + calculated_rate * 0.5)
        / (df_regional_final["Population_Thousands"] - 0.5)
    )

    print("\nEmployment rate consistency checks:")
    print(len(rate_difference))

    print("\nMean absolute rate difference:")
    print(rate_difference.mean())

    print("\nMaximum absolute rate difference:")
    print(rate_difference.max())

    print("\nRate inconsistencies beyond tolerance:")
    print((rate_difference > rate_tolerance + 1e-8).sum())

    # REGIONAL AND TEMPORAL COMPLETENESS

    expected_index = pd.MultiIndex.from_product(
        [
            sorted(df_regional_final["NUTS2"].unique()),
            range(2021, 2026),
            ["Total", "Male", "Female"]
        ],
        names=["NUTS2", "Year", "Gender"]
    )

    actual_index = pd.MultiIndex.from_frame(
        df_regional_final[["NUTS2", "Year", "Gender"]]
    )

    missing_combinations = expected_index.difference(
        actual_index
    )

    unexpected_combinations = actual_index.difference(
        expected_index
    )

    print("\nExpected observations:")
    print(len(expected_index))

    print("\nActual observations:")
    print(len(actual_index))

    print("\nMissing combinations:")
    print(len(missing_combinations))

    print("\nUnexpected combinations:")
    print(len(unexpected_combinations))

    # D1-D3 COMPATIBILITY VALIDATION

    df_education_regional = pd.read_csv(
        ROOT / "processed_data/D1_education_regional.csv"
    )

    merge_keys = ["NUTS2", "Year", "Gender"]

    d1_keys = df_education_regional[
        merge_keys
    ].drop_duplicates()

    d3_keys = df_regional_final[
        merge_keys
    ].drop_duplicates()

    compatibility = d1_keys.merge(
        d3_keys,
        on=merge_keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    print("\nD1 unique key combinations:")
    print(len(d1_keys))

    print("\nD3 unique key combinations:")
    print(len(d3_keys))

    print("\nD1-D3 compatibility results:")
    print(compatibility["_merge"].value_counts())

    # DATA EXPORT



    output_directory = OUT
    output_directory.mkdir(exist_ok=True)

    df_regional_final.to_csv(
        output_directory / "D3_regional_labour.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nRegional labour dataset exported successfully!")

    print("\nExported file:")
    print("processed_data/D3_regional_labour.csv")

    print("\nFinal dataset dimensions:")
    print(df_regional_final.shape)


def prepare_d4():
    # DATA LOADING

    file_path = ROOT / "data/D4_provincial_employment.xls"

    df_provincial = pd.read_excel(
        file_path,
        header=None
    )

    # INITIAL DATA INSPECTION

    print("\nDataset dimensions:")
    print(df_provincial.shape)

    print("\nFirst 15 rows:")
    print(df_provincial.head(15).to_string())

    print("\nLast 10 rows:")
    print(df_provincial.tail(10).to_string())

    print("\nData types:")
    print(df_provincial.dtypes)

    print("\nMissing values per column:")
    print(df_provincial.isnull().sum())

    # DATA CLEANING

    df_provincial_clean = df_provincial.copy()

    # Retain only provincial observations
    df_provincial_clean = df_provincial_clean.iloc[7:88].copy()

    # Remove completely empty columns
    df_provincial_clean = df_provincial_clean.dropna(
        axis=1,
        how="all"
    )

    # Reset row indices
    df_provincial_clean = df_provincial_clean.reset_index(
        drop=True
    )

    print("\nCleaned dataset dimensions:")
    print(df_provincial_clean.shape)

    print("\nFirst 10 rows:")
    print(df_provincial_clean.head(10).to_string())

    print("\nRemaining columns:")
    print(df_provincial_clean.columns.tolist())

    print("\nMissing values:")
    print(df_provincial_clean.isnull().sum())

    # QUALITY FLAG INSPECTION

    flag_columns = {
        2022: 3,
        2023: 8,
        2024: 13,
        2025: 18
    }

    for year, column in flag_columns.items():

        print(f"\nPotential quality flags for {year}:")

        flagged_rows = df_provincial_clean.loc[
            df_provincial_clean[column].notna(),
            [0, 1, column]
        ]

        print(flagged_rows.to_string(index=False))

    # VARIABLE STANDARDIZATION

    column_mapping = {
        0: "NUTS3",
        1: "Province",

        2: "Employment_Rate_2022",
        3: "Quality_Flag_2022",
        4: "CI_Lower_2022",
        5: "CI_Upper_2022",

        7: "Employment_Rate_2023",
        8: "Quality_Flag_2023",
        9: "CI_Lower_2023",
        10: "CI_Upper_2023",

        12: "Employment_Rate_2024",
        13: "Quality_Flag_2024",
        14: "CI_Lower_2024",
        15: "CI_Upper_2024",

        17: "Employment_Rate_2025",
        18: "Quality_Flag_2025",
        19: "CI_Lower_2025",
        20: "CI_Upper_2025"
    }

    df_provincial_clean = df_provincial_clean.rename(
        columns=column_mapping
    )

    print("\nStandardized column names:")
    print(df_provincial_clean.columns.tolist())

    print("\nStandardized dataset:")
    print(df_provincial_clean.head().to_string())

    # QUALITY FLAG STANDARDIZATION

    years = range(2022, 2026)

    for year in years:

        column = f"Quality_Flag_{year}"

        # Validate original flag values
        original_flags = (
            df_provincial_clean[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        assert original_flags.eq("(1)").all(), (
            f"Unexpected quality flag in {year}"
        )

        # Convert flags into binary indicators
        df_provincial_clean[column] = (
            df_provincial_clean[column]
            .notna()
            .astype(int)
        )

    print("\nStandardized quality flags:")

    for year in years:
        column = f"Quality_Flag_{year}"

        print(f"\n{year}:")
        print(
            df_provincial_clean[column]
            .value_counts()
            .sort_index()
        )

    # DATA RESTRUCTURING

    df_provincial_long = pd.wide_to_long(
        df_provincial_clean,
        stubnames=[
            "Employment_Rate",
            "Quality_Flag",
            "CI_Lower",
            "CI_Upper"
        ],
        i=["NUTS3", "Province"],
        j="Year",
        sep="_",
        suffix=r"\d{4}"
    ).reset_index()

    # Reorder columns

    df_provincial_long = df_provincial_long[
        [
            "NUTS3",
            "Province",
            "Year",
            "Employment_Rate",
            "CI_Lower",
            "CI_Upper",
            "Quality_Flag"
        ]
    ]

    df_provincial_long = (
        df_provincial_long
        .sort_values(["Province", "Year"])
        .reset_index(drop=True)
    )

    print("\nLong format dataset:")
    print(df_provincial_long.head(20).to_string())

    print("\nLong format dimensions:")
    print(df_provincial_long.shape)

    print("\nObservations per year:")
    print(
        df_provincial_long["Year"]
        .value_counts()
        .sort_index()
    )

    print("\nNumber of unique provinces:")
    print(df_provincial_long["Province"].nunique())

    print("\nMissing values:")
    print(df_provincial_long.isnull().sum())

    print("\nDuplicate province-year observations:")
    print(
        df_provincial_long.duplicated(
            subset=["NUTS3", "Year"]
        ).sum()
    )

    print("\nTotal quality flags:")
    print(df_provincial_long["Quality_Flag"].sum())

    # TEMPORAL HARMONIZATION

    df_provincial_long["Year"] = (
        df_provincial_long["Year"].astype(int)
    )

    print("\nAvailable years:")
    print(sorted(df_provincial_long["Year"].unique()))

    print("\nObservations per year:")
    print(
        df_provincial_long["Year"]
        .value_counts()
        .sort_index()
    )

    print("\nObservations outside the research period:")
    print(
        (~df_provincial_long["Year"].between(2022, 2025)).sum()
    )

    # GEOGRAPHICAL HARMONIZATION

    for column in ["NUTS3", "Province"]:

        df_provincial_long[column] = (
            df_provincial_long[column]
            .astype("string")
            .str.strip()
            .str.normalize("NFC")
        )

    # Extract NUTS2 codes from NUTS3 identifiers

    df_provincial_long["NUTS2"] = (
        df_provincial_long["NUTS3"].str[:4]
    )

    print("\nNumber of unique provinces:")
    print(df_provincial_long["Province"].nunique())

    print("\nNumber of unique NUTS3 codes:")
    print(df_provincial_long["NUTS3"].nunique())

    print("\nNumber of unique NUTS2 codes:")
    print(df_provincial_long["NUTS2"].nunique())

    print("\nInvalid NUTS3 codes:")
    print(
        (~df_provincial_long["NUTS3"]
         .str.fullmatch(r"TR[A-Z0-9]{3}", na=False)).sum()
    )

    print("\nGeographical identifiers:")
    print(
        df_provincial_long[
            ["Province", "NUTS3", "NUTS2"]
        ]
        .drop_duplicates()
        .head(15)
        .to_string(index=False)
    )

    print("\nDataset dimensions:")
    print(df_provincial_long.shape)

    # NUMERICAL STANDARDIZATION

    numeric_columns = [
        "Employment_Rate",
        "CI_Lower",
        "CI_Upper"
    ]

    for column in numeric_columns:

        df_provincial_long[column] = pd.to_numeric(
            df_provincial_long[column],
            errors="raise"
        ).astype(float)

    df_provincial_long["Quality_Flag"] = (
        df_provincial_long["Quality_Flag"].astype(int)
    )

    print("\nStandardized data types:")
    print(df_provincial_long.dtypes)

    print("\nDescriptive statistics:")
    print(
        df_provincial_long[numeric_columns]
        .describe()
        .to_string()
    )

    # FINAL VARIABLE SELECTION

    selected_columns = [
        "NUTS3",
        "NUTS2",
        "Province",
        "Year",
        "Employment_Rate",
        "CI_Lower",
        "CI_Upper",
        "Quality_Flag"
    ]

    df_provincial_final = (
        df_provincial_long[selected_columns]
        .sort_values(["Province", "Year"])
        .reset_index(drop=True)
    )

    print("\nFinal provincial dataset:")
    print(df_provincial_final.head(15).to_string())

    print("\nFinal dataset dimensions:")
    print(df_provincial_final.shape)

    # STRUCTURAL AND NUMERICAL VALIDATION

    print("\nMissing values:")
    print(df_provincial_final.isnull().sum())

    print("\nDuplicate province-year observations:")
    print(
        df_provincial_final.duplicated(
            subset=["NUTS3", "Year"]
        ).sum()
    )

    print("\nInvalid employment rates:")
    print(
        (~df_provincial_final["Employment_Rate"]
         .between(0, 100)).sum()
    )

    print("\nInvalid quality flags:")
    print(
        (~df_provincial_final["Quality_Flag"]
         .isin([0, 1])).sum()
    )

    print("\nTotal flagged observations:")
    print(df_provincial_final["Quality_Flag"].sum())

    # CONFIDENCE INTERVAL VALIDATION

    lower = df_provincial_final["CI_Lower"]
    upper = df_provincial_final["CI_Upper"]
    rate = df_provincial_final["Employment_Rate"]

    print("\nInvalid lower confidence limits:")
    print((~lower.between(0, 100)).sum())

    print("\nInvalid upper confidence limits:")
    print((~upper.between(0, 100)).sum())

    print("\nReversed confidence intervals:")
    print((lower > upper).sum())

    print("\nEmployment rates outside confidence intervals:")
    print(
        ((rate < lower) | (rate > upper)).sum()
    )

    print("\nZero-width confidence intervals:")
    print((upper == lower).sum())

    # CONFIDENCE INTERVAL WIDTH ANALYSIS

    ci_width = (
        df_provincial_final["CI_Upper"]
        - df_provincial_final["CI_Lower"]
    )

    print("\nConfidence interval width statistics:")
    print(ci_width.describe())

    df_ci_analysis = df_provincial_final.copy()

    df_ci_analysis["CI_Width"] = ci_width

    print("\nConfidence interval width by quality flag:")

    print(
        df_ci_analysis.groupby("Quality_Flag")["CI_Width"]
        .agg(["count", "mean", "median", "min", "max"])
        .to_string()
    )

    print("\nTop 10 widest confidence intervals:")

    print(
        df_ci_analysis.nlargest(10, "CI_Width")[
            [
                "Province",
                "Year",
                "Employment_Rate",
                "CI_Lower",
                "CI_Upper",
                "CI_Width",
                "Quality_Flag"
            ]
        ].to_string(index=False)
    )

    # GEOGRAPHICAL AND TEMPORAL COMPLETENESS

    expected_index = pd.MultiIndex.from_product(
        [
            sorted(df_provincial_final["NUTS3"].unique()),
            range(2022, 2026)
        ],
        names=["NUTS3", "Year"]
    )

    actual_index = pd.MultiIndex.from_frame(
        df_provincial_final[["NUTS3", "Year"]]
    )

    missing_combinations = expected_index.difference(
        actual_index
    )

    unexpected_combinations = actual_index.difference(
        expected_index
    )

    print("\nExpected observations:")
    print(len(expected_index))

    print("\nActual observations:")
    print(len(actual_index))

    print("\nMissing province-year combinations:")
    print(len(missing_combinations))

    print("\nUnexpected province-year combinations:")
    print(len(unexpected_combinations))

    print("\nInconsistent NUTS3-to-province mappings:")
    print(
        (
            df_provincial_final.groupby("NUTS3")["Province"]
            .nunique() != 1
        ).sum()
    )

    print("\nInconsistent province-to-NUTS3 mappings:")
    print(
        (
            df_provincial_final.groupby("Province")["NUTS3"]
            .nunique() != 1
        ).sum()
    )

    # D1-D4 COMPATIBILITY VALIDATION

    df_education_provincial = pd.read_csv(
        ROOT / "processed_data/D1_education_provincial.csv"
    )

    df_education_provincial["Province"] = (
        df_education_provincial["Province"]
        .astype("string")
        .str.strip()
        .str.normalize("NFC")
    )

    df_d1_filtered = df_education_provincial[
        (df_education_provincial["Year"].between(2022, 2025))
        & (df_education_provincial["Gender"] == "Total")
    ].copy()

    merge_keys = ["Province", "Year"]

    d1_keys = df_d1_filtered[
        merge_keys
    ].drop_duplicates()

    d4_keys = df_provincial_final[
        merge_keys
    ].drop_duplicates()

    compatibility = d1_keys.merge(
        d4_keys,
        on=merge_keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    print("\nD1 unique key combinations:")
    print(len(d1_keys))

    print("\nD4 unique key combinations:")
    print(len(d4_keys))

    print("\nD1-D4 compatibility results:")
    print(compatibility["_merge"].value_counts())

    print("\nUnmatched observations:")
    print(
        compatibility[
            compatibility["_merge"] != "both"
        ].to_string(index=False)
    )

    # DATA EXPORT



    output_directory = OUT
    output_directory.mkdir(exist_ok=True)

    df_provincial_final.to_csv(
        output_directory / "D4_provincial_employment.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nProvincial employment dataset exported successfully!")

    print("\nExported file:")
    print("processed_data/D4_provincial_employment.csv")

    print("\nFinal dataset dimensions:")
    print(df_provincial_final.shape)


def run_model():
    def read(name):
        return pd.read_csv(OUT / (name + '.csv'))  # Preserve column names from the project.

    # A1 • Her ilde eğitim gruplarının nüfus paylarıyla ulusal oranları ağırlıklandır.
    # A1. Keep the total-sex rows because D4 covers the whole province.
    edu = read('D1_education_provincial').query("Gender == 'Total' and Year <= 2024 and Education_Group != 'Unknown'")
    nat = read('D2_national_labour').query("Gender == 'Total' and Year <= 2024").rename(columns={'Education':'Education_Group','Employment_Rate':'National'})
    reg = read('D3_regional_labour').query("Gender == 'Total' and Year <= 2024").rename(columns={'Employment_Rate':'Regional'})
    target = read('D4_provincial_employment')[['Province','NUTS2','Year','Employment_Rate']]
    print('Inputs after selection',len(edu),len(nat),len(reg),len(target))
    # Reuse the report's section 5 weighting at province level, restricted to the four known groups.
    detail = edu.merge(nat[['Education_Group','Year','National']],on=['Education_Group','Year'],how='left',validate='many_to_one')
    keys = ['Province','Year']
    assert detail.National.notna().all() and not detail.duplicated(keys+['Education_Group']).any()
    assert detail.groupby(keys).size().eq(4).all()  # Prevent incomplete weights.
    detail['Weight'] = detail.Population / detail.groupby(keys).Population.transform('sum')  # Normalize known counts within each province-year.
    detail['Contribution'] = detail.Weight * detail.National  # Weight each national rate by local education mix.
    mix = detail.groupby(keys,as_index=False).Contribution.sum().rename(columns={'Contribution':'Expected'})
    # A2 • Örneğin 2024 girdilerini 2025 il istihdamıyla eşleştir.
    # A2. Match prior-year predictors to each outcome. Never use current regional employment.
    mix['Year'] += 1
    reg = reg.assign(Year=reg.Year+1)
    df = target.merge(mix,on=keys,how='left',validate='one_to_one')
    df = df.merge(reg[['NUTS2','Year','Regional']],on=['NUTS2','Year'],how='left',validate='many_to_one')
    assert len(df)==324 and not df.isna().any().any() and df.groupby('Year').Province.nunique().eq(81).all()
    df.to_csv(ROOT/'model_rows.csv',index=False)  # Inspect all 324 matches.
    train = df[df.Year <= 2023]  # Learn using the first two outcome years.
    val = df[df.Year == 2024]  # Compare models on the same 81 rows.
    test = df[df.Year == 2025]  # Reserve the latest year for final scoring.
    print('A2',len(train),len(val),len(test))
    def score(error):
        return error.abs().mean(), (error**2).mean()  # MAE in percentage points, MSE in squared points.

    # V0 predicts the training mean. V1 fits a line. V2 adds one regional variable.
    mean = train.Employment_Rate.mean()
    print('V0 mean', mean)
    print('D4 quality flags', read('D4_provincial_employment').Quality_Flag.sum())
    inputs = [[], ['Expected'], ['Expected','Regional']]
    # V1 • Tek girdili doğrusal regresyon
    model_1 = LinearRegression().fit(train[inputs[1]], train.Employment_Rate)
    # V2 • Aynı eğitim satırlarına bölgesel oranı ekle
    model_2 = LinearRegression().fit(train[inputs[2]], train.Employment_Rate)
    fits = [None, model_1, model_2]
    for i in [1, 2]:
        print(f'V{i}', 'intercept', fits[i].intercept_, 'slopes', dict(zip(inputs[i], fits[i].coef_)))
    def predict(i,rows):
        return mean if i==0 else fits[i].predict(rows[inputs[i]])  # Keep the original training fit.
    validation = val.copy()
    scores = []
    for i in range(3):
        error = val.Employment_Rate - predict(i,val)  # Subtract each estimate from the observation.
        validation[f"V{i}_Error"] = error
        scores.append(score(error))
        print('V'+str(i),scores[-1], 'largest absolute miss',val.loc[error.abs().idxmax(),'Province'], error.loc[error.abs().idxmax()])
    print('V2 minus V1', [a-b for a,b in zip(scores[2],scores[1])])
    best = min(range(3),key=lambda i:scores[i])  # Lowest validation MAE, then MSE for ties.
    # T1. Evaluate only the winner and retain all unrounded predictions.
    cases = test.copy()
    cases['Estimate'] = predict(best,test)
    cases['Error'] = cases.Employment_Rate - cases.Estimate
    cases['Absolute'] = cases.Error.abs()
    cases['Squared'] = cases.Error**2
    print('T1 selected V'+str(best),score(cases.Error))
    print(cases[cases.Province.isin(['Elazığ','Adana','İstanbul'])].to_string(index=False))
    cases.to_csv(ROOT/'test_cases.csv',index=False)

    validation.to_csv(ROOT / 'validation_cases.csv', index=False)
    summary = pd.DataFrame(scores + [score(cases.Error)], columns=['MAE','MSE'])
    summary.insert(0, 'Run', ['V0','V1','V2','T1'])
    summary.to_csv(ROOT / 'scores.csv', index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    prepare_d1()
    # Ayrıntılı tablo çıktılarını konsol yerine günlük dosyasına yaz.
    with (ROOT / 'preprocessing.log').open('w', encoding='utf-8') as log:
        with redirect_stdout(log):
            prepare_d2()
            prepare_d3()
            prepare_d4()
    run_model()
