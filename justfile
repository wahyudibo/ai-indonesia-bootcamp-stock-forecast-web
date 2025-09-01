# Variables
IMAGE_NAME := "stock-forecast"
DOCKER_COMPOSE := "docker compose"

# Build the Docker image
build:
    {{DOCKER_COMPOSE}} build --no-cache

delete:
    docker rmi {{IMAGE_NAME}}

# Run the app with docker-compose
up:
    {{DOCKER_COMPOSE}} up -d

# Stop the containers
down:
    {{DOCKER_COMPOSE}} down

# Restart the service (pull latest image + restart)
restart:
    {{DOCKER_COMPOSE}} pull
    {{DOCKER_COMPOSE}} up -d

# View logs
logs:
    {{DOCKER_COMPOSE}} logs -f

# Run shell inside container
shell:
    docker exec -it $({{DOCKER_COMPOSE}} ps -q stock-forecast) /bin/bash

# Prune unused images/containers
prune:
    docker system prune -af
