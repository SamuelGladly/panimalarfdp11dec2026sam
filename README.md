# panimalarfdp11dec2026sam

Before reusing the code, Kindly connect me on linkedin , tq

https://www.linkedin.com/in/samuel-solomon-116884244/

also I runned all these python codes on windows powershell , python version 3.11.9

use venv , so that u can run program without disturbing the global python libraries

eg,,,

cd C:\Projects\clima-agent-rag 

.\venv\Scripts\Activate.ps1 


to remove the ingest use the code ,,,

cd C:\Projects\clima-agent-rag
Remove-Item -Recurse -Force chroma_db -ErrorAction SilentlyContinue
Remove-Item -Force data\*.pdf -ErrorAction SilentlyContinue

then add new pdf, and then use python ingest.py

