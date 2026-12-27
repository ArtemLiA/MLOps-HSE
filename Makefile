docker-image:
	docker build -t fashion-inference:lts .

docker-container:
	docker run --rm -d --name mlops-hse -p 8000:8000 fashion-inference:lts

sbom:
	syft fashion-inference:lts -o cyclonedx-json=sbom.cyclonedx.json
