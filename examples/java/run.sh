#!/bin/sh
# Java parity harness without Maven: fetch the three jars from Maven Central once, compile, run.
# Maven coordinates: com.microsoft.onnxruntime:onnxruntime:1.20.0 (Android: onnxruntime-android),
# org.bouncycastle:bcprov-jdk18on:1.78.1, com.google.code.gson:gson:2.11.0. JDK 17+.
set -e
cd "$(dirname "$0")"
M=https://repo1.maven.org/maven2
mkdir -p lib
for j in com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar \
         org/bouncycastle/bcprov-jdk18on/1.78.1/bcprov-jdk18on-1.78.1.jar \
         com/google/code/gson/gson/2.11.0/gson-2.11.0.jar; do
  [ -f "lib/$(basename $j)" ] || curl -fsSL -o "lib/$(basename $j)" "$M/$j"
done
CP="lib/onnxruntime-1.20.0.jar:lib/bcprov-jdk18on-1.78.1.jar:lib/gson-2.11.0.jar"
javac -encoding UTF-8 -cp "$CP" -d build Featurize.java Parity.java
java -cp "build:$CP" Parity ../.. "$@"
