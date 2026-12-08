# Download the Lending Club data (2007 to 2018Q4) from Kaggle, on Windows PowerShell.
# One-time setup:
#   1. kaggle.com -> your profile -> Settings -> API -> "Create New Token"
#   2. move the downloaded kaggle.json to  C:\Users\<you>\.kaggle\kaggle.json
#   3. pip install kaggle
# Then, from the repo root:  .\scripts\download_data.ps1

kaggle datasets download -d wordsforthewise/lending-club -p data
Expand-Archive -Path data\lending-club.zip -DestinationPath data -Force
Get-ChildItem data -Recurse -Filter "accepted_2007_to_2018Q4.csv.gz" |
    Move-Item -Destination data -Force
Write-Host "Ready: data\accepted_2007_to_2018Q4.csv.gz"
