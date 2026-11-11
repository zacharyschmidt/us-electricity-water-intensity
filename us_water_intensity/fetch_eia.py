"""Download the EIA-860 and EIA-923 annual zips (2010-2025) that stage 3 reads.

    python -m us_water_intensity.fetch_eia

saved to data/external/eia860/ and data/external/eia923/

EIA-923 supplies monthly cooling-water volumes (Schedule 8D) and
net generation by fuel (Page 1)
EIA-860 supplies generator summer capacity and,
for 2010-2013, the cooling type and water codes of each cooling system

EIA keeps the newest release under .../xls/ and moves older ones to
.../archive/xls/ when the next year comes out, so both locations are tried.
Every file is checked against the SHA-256 checksum of the copy used for the
published results
"""

from us_water_intensity import config
from us_water_intensity.fetch_egrid import download, is_current, sha256

YEARS = range(2010, 2026)
EIA = "https://www.eia.gov/electricity/data"

# Year -> SHA-256 of eia860<year>.zip and f923_<year>.zip.
EIA860_SHA256 = {
    2010: "2de9ea2c48282a6a82ffa7af02739eb8d53a1b66abbe635a6b304cdf72d1bf3e",
    2011: "f246724d305879e26cba16cae68ece7e721f622034f132328fddf692d21682a6",
    2012: "278caba46fff28753b8d964b8a053d387de3d11a1bf92c2fbb05e6b456936cad",
    2013: "654f19d965b228ef34d3914a9677a1ae5cd184217c01f18f6edc86b2b9378eb3",
    2014: "9b4dfeb589523ad069c0b54362a64b0222d2983ca4e6a819d066ca1d98e868a2",
    2015: "d93225cc01f24f8eaf4b8b447b83c2b527608391b12a573819b1b2b6e2888334",
    2016: "27d17d22b9cf0da8167579a05ae04383ba3b3432f53080af84a99427b9020124",
    2017: "da9f1a1f8528324ff47019229d0f3648efe8c5997f18449f10d6aad2daa68e5c",
    2018: "46864f69f190da9a0d1096964984219d7728b4c626c3bc8a48767507632b18df",
    2019: "6fe0d37858359c50772fbcb1a6cfca0a3fbf442423ddf4e0d33df929caa1ea7b",
    2020: "ce519fd0b02c74b8c4231dc023bf07f922ae5f2a018fcaf88914502f61aa89ea",
    2021: "ac35e582335ed5f82c1177361d6e8e82cff083ae85a5ec668815d21e0aef3ee5",
    2022: "a6f6b00f480ccfb7436804f5cb9984f27c3e0c20cfcbe9b4ed057285b5a68980",
    2023: "1447e23e608bea1523961542a90eb93ea86715067a37f211282541461049b46f",
    2024: "0aaae04812cd4ab87a3e346bdf93848a3cc15053fd4dc2a4cf82d2aeac95f12b",
    2025: "2b27929d26cc1da9ad6a530da1cac6718cd8496098ee560c4d47cfffd96d08ba",
}
EIA923_SHA256 = {
    2010: "ad78232bbc2cbc32fe91fc27539e7f7506ef216c7ab2feea45375182be1967ca",
    2011: "cc1dfd5a90c0b49c7e853cb03d84a51b97aa6d330070e4a1af65fb4abc10e828",
    2012: "99e936f3eab3c3883197b2a8950353cf1fb55d6b8efeeacc8bb891871bbcd066",
    2013: "60b14d0587ff600861c2761f4133c86b8404bc86abf09816737484f49ba3ad66",
    2014: "9e91ff0acd4163230d0c248171d6b7bb7c79047122d4802446f158c852af20d7",
    2015: "da903cbf95e36c2e047356e56c8ce2f2dd2c8bcda701b52c0854200048ead0f3",
    2016: "86a306a07db6f3f7f19c898694c735bef7ce94fc254a088a305570547006fdbe",
    2017: "36a30bf77c40b9e8651967afe14c619904769fe4b67e3ec4785e218dfde0ac1f",
    2018: "44e6447730d755fb5d41d6c0c91e34ae0b9fab9f8b4c17559627bdad1e030007",
    2019: "c2fd692e7994dda8e7b04645c3cac4881c471003d417d8419da20ba015be7cce",
    2020: "b8c6516cc0ae306abffc03a4af393de496d52b84b41347521f7acb184a4f7bf9",
    2021: "9db69876593a669a0a02aa67ea3abaebf7dc0ea961424912c75156432851ccd8",
    2022: "2f030b7da3802b9310ecd93ef98014890d3519e6d1db55e5a49173121e5e82e4",
    2023: "f96326c003bcdc0534144718c96fa8c31f803190e92b936b97d210db27acc557",
    2024: "272055f2d748f6486fc3076abd5a40ec736dbff45458bdb4c895761278c50f2b",
    2025: "1bff7092a86f6678c069c986829da5a23104048fc1aafb65b0776e3c904284de",
}


def fetch(form, path, expected):
    """Download `path` from EIA's archive or current folder, whichever serves the expected file."""
    if is_current(path, expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for folder in ("archive/xls", "xls"):
        url = f"{EIA}/{form}/{folder}/{path.name}"
        try:
            download(url, path)
        except Exception as err:          # try the other folder
            print(f"  not available: {err}")
            continue
        if sha256(path) == expected:
            return
        print("  not the expected file (EIA serves a web page for missing archive files)")
        path.unlink()
    raise RuntimeError(f"{path.name}: no EIA download matched SHA-256 {expected}. "
                       "EIA may have revised or moved the file.")


def main():
    for year in YEARS:
        fetch("eia860", config.EIA860_DIR / f"eia860{year}.zip", EIA860_SHA256[year])
        fetch("eia923", config.EIA923_DIR / f"f923_{year}.zip", EIA923_SHA256[year])
    print(f"EIA files are in {config.EIA860_DIR} and {config.EIA923_DIR}")


if __name__ == "__main__":
    main()
