build:
	PYTHONPATH=src pyinstaller --name kaltsit --onefile --paths src src/cmd/main.py

run:
	. ./.env && make build && ./dist/kaltsit

run-stag:
	. ./.env && PYTHONPATH=src python3 ./src/cmd/main.py

