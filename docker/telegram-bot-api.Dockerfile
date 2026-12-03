FROM ubuntu:24.04 AS build

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates clang cmake git gperf libc++-dev libc++abi-dev make \
    libssl-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
RUN git clone --recursive --depth 1 https://github.com/tdlib/telegram-bot-api.git /src
RUN cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-stdlib=libc++" -DCMAKE_INSTALL_PREFIX=/opt/telegram-bot-api
RUN cmake --build /build --target install --parallel 4

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libc++1 libc++abi1 libssl3t64 zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/telegram-bot-api /opt/telegram-bot-api
RUN mkdir -p /var/lib/telegram-bot-api /var/tmp/telegram-bot-api
EXPOSE 8081
ENTRYPOINT ["/opt/telegram-bot-api/bin/telegram-bot-api"]
CMD ["--local", "--http-ip-address=0.0.0.0", "--http-port=8081", "--dir=/var/lib/telegram-bot-api", "--temp-dir=/var/tmp/telegram-bot-api"]
