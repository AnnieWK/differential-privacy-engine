.PHONY: install test results docker

install:
	pip install -r requirements.txt

test:
	python run_tests.py

# Pass ADULT=data/adult.data to use the real UCI Adult file (recommended for the README).
results:
	python experiments/run_utility.py $(if $(ADULT),--adult $(ADULT),)
	python experiments/run_attack.py

docker:
	docker build -t dp-engine .
	docker run --rm dp-engine
