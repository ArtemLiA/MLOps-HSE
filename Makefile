docker-image:
	docker build -t fashion-mnist:lts .
	syft fashion-mnist:lts -o cyclonedx-json=sbom.cyclonedx.json

