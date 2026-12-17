# The camera image of DROID (python 3.8, RealSense, zerorpc) + the clients of the policies
FROM droid_realsense
RUN pip install --no-cache-dir json_numpy==1.0.1 requests msgpack==1.0.8 dm-tree==0.1.8 websockets==11.0.3 typing_extensions
# openpi-client without its dependencies: it asks for a more recent python
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
  && pip install --no-cache-dir --no-deps "git+https://github.com/Physical-Intelligence/openpi#subdirectory=packages/openpi-client"
