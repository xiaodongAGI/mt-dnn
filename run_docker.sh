#!/bin/bash

# Variables
IMAGE_NAME="allenlao/pytorch-mt-dnn:v1.3"                    # Docker image name (you can replace with your preferred image)
CONTAINER_NAME="mtdnn"             # Name for the container
HOST_PORT=8080                        # Host port to map to the container's port
CONTAINER_PORT=80                     # Container's internal port
HOST_DIR="$(pwd)/my_data"             # Host directory to mount (adjust path as needed)
CONTAINER_DIR="/usr/share/nginx/html" # Container directory for the mount (e.g., for nginx html files)

# Create the host directory if it doesn't exist
mkdir -p $HOST_DIR

# Pull the Docker image
echo "Pulling Docker image: $IMAGE_NAME"
docker pull $IMAGE_NAME

# Run the Docker container with volume mount
echo "Starting Docker container: $CONTAINER_NAME with volume mount"
docker run -it --rm \
    --name $CONTAINER_NAME \
    -v /Users/otter/Workstation:/otter \
    $IMAGE_NAME bash

# Check if the container is running
if [ $(docker ps -q -f name=$CONTAINER_NAME) ]; then
    echo "Container $CONTAINER_NAME is running and accessible at http://localhost:$HOST_PORT"
    echo "Host directory $HOST_DIR is mounted to container directory $CONTAINER_DIR"
else
    echo "Failed to start the container."
fi

