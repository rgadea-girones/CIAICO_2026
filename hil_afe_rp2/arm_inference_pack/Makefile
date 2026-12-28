# Makefile — Pack de Inferencia ARM del Trio Final CIAICO (Red Pitaya Gen 2 / PC)
CC ?= gcc
CFLAGS_RP = -O3 -std=c99 -Wall -Wextra -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -ffast-math
CFLAGS_PC = -O3 -std=c99 -Wall -Wextra

all: rp

rp:
	$(CC) $(CFLAGS_RP) bench_trio_arm.c -lm -o bench_trio_arm

pc:
	$(CC) $(CFLAGS_PC) bench_trio_arm.c -lm -o bench_trio_arm

clean:
	rm -f bench_trio_arm bench_trio_arm.exe
