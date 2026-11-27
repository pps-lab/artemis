#!/usr/bin/env zsh
set -xe
trap "exit" INT TERM
#trap "kill 0" EXIT

# arg1: name = ['mnist', 'resnet', 'dlrm', 'mobilenet', 'vgg', 'gpt2', 'diffusion']
# arg2: pc_type = ['kzg', 'ipa']
# arg3: cp_snark = ['no_com', 'poly', 'poly_merged', 'pedersen', 'cp_link', 'cp_link+', 'cp_link_fast', 'poseidon', 'sha256', 'zkfft', 'bary', 'cp_link_lego']
# arg4: num_runs - int
# arg5: code directory
# example: ./test.zsh mnist kzg nocom 5 .
# example (zkfft): ./test.zsh mnist ipa zkfft 1 .

name="$1"
pc_type="$2"
cp_snark="$3"
num_runs="$4"
dir="$5"

# NOTE: no '+nightly' here: the toolchain is pinned by rust-toolchain.toml (nightly-2024-05-09);
# '+nightly' would pick whatever 'nightly' points to on the machine, which may not build the deps.
# Build from inside the code directory: rustup resolves rust-toolchain.toml from the current directory,
# not from --manifest-path, so building from a results directory (as doe-suite does) would use the
# default (stable) toolchain and fail on the nightly features.
(cd "$dir" && cargo build --release --bin time_circuit)
mkdir -p results
mkdir -p $dir'/params_ipa'
mkdir -p $dir'/params_kzg_Bls12'
mkdir -p $dir'/params_kzg_Bn256'

cols=0
rows=0
poly_cols=0
cplink=false
poly_com=false
pedersen=false
slow=true
zkfft=false
bary=false
lego=false
merged=false

case "$name" in
    mnist)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=10
            rows=19
            poly_cols=0
        # elif [ "$cp_snark" = "pedersen" ]; then
        #     cols=10
        #     rows=19
        else
            cols=10
            rows=15
            poly_cols=3
        fi

        ;;
    
    resnet18)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=13
            rows=20
            poly_cols=0
        else
            cols=15
            rows=19
            poly_cols=1
        fi
        name='cifar10'
        echo "Running ResNet task..."
        ;;
    
    dlrm)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=11
            rows=21
            poly_cols=0
        elif [ "$cp_snark" = "cp_link" ] || [ "$cp_snark" = "apollo_slow" ]; then
            cols=6
            rows=20
        else
            cols=9
            rows=19
            poly_cols=2
        fi
        echo "Running DLRM task..."
        ;;
    
    mobilenet)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=20
            rows=24
            poly_cols=0
        else 
            cols=20
            rows=23
            poly_cols=1
        fi 
        echo "Running MobileNet task..."
        ;;
    
    vgg)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=12
            rows=25
            poly_cols=0
        elif [ "$cp_snark" = "cp_link" ] || [ "$cp_snark" = "apollo_slow" ]; then
            cols=10
            rows=24
        else 
            cols=17
            rows=22
            poly_cols=4
        fi 
        echo "Running VGG task..."
        ;;
    
    gpt2)
        if [ "$cp_snark" = "poseidon" ]; then
            # Single Poseidon sponge (Pow5 chip: 4 advice columns) over the packed weights needs ~135M rows
            # whatever the column count: 154.7M rows in total at 20 columns, above 2^27 (src/bin/row_count.rs),
            # so k = 28. gpt2_p.msgpack has num_random = 1024, the FC layers need 2304 (gpt2.msgpack: 60001).
            cols=20
            rows=28
            poly_cols=0
            export NUM_RANDOM=60001
        elif [ "$cp_snark" = "sha256" ]; then
            cols=20
            rows=27
            poly_cols=0
        elif [ "$cp_snark" = "cp_link" ] || [ "$cp_snark" = "apollo_slow" ]; then
            cols=10
            rows=27
        else 
            cols=13
            rows=25
            poly_cols=3
        fi 
        echo "Running GPT-2 task..."
        ;;
    
    diffusion)
        if [ "$cp_snark" = "poseidon" ] || [ "$cp_snark" = "sha256" ]; then
            cols=16
            rows=26
            poly_cols=0
        elif [ "$cp_snark" = "cp_link" ] || [ "$cp_snark" = "apollo_slow" ]; then
            cols=15
            rows=25
        else 
            cols=29
            rows=24
            poly_cols=2
        fi 
        echo "Running Diffusion task..."
        ;;
    
    *)
        echo "Error: Unknown case '$case'"
        echo "Available cases: mnist, resnet, dlrm, mobilenet, vgg, gpt2, diffusion"
        exit 1
        ;;
esac

name_ipt=$name

case "$cp_snark" in
    no_com)
        cp_link=false
        poly_com=false
        poly_cols=0
        ;;

    cp_link_fast)
        cp_link=true
        poly_com=false
        slow=false
        poly_cols=0
        ;; 

    apollo_slow)
        cp_link=true
        poly_com=false
        slow=false
        poly_cols=1
        ;; 
    poly)
        cp_link=false
        poly_com=true
        ;;
    
    cp_link+)
        cp_link=true
        poly_com=false
        ;;
    
    poseidon)
        cp_link=false
        poly_com=false
        name=$name'_p'
        ;;

    sha256)
        # Same circuit as Poseidon (the _p models commit to the weights and the output), but the
        # commitment hash is SHA-256 (halo2_gadgets Table16 + feed-forward, src/commitments/sha256_commit.rs).
        cp_link=false
        poly_com=false
        name=$name'_p'
        export COMMIT_HASH=sha256
        ;;

    cp_link)
        cp_link=true
        poly_com=false
        poly_cols=0
        ;;

    poly_merged)
        # Artemis Horner with the weights row-major in the general advice columns (no dedicated
        # weight columns): one extra column (the accumulator) instead of poly_cols + 1.
        cp_link=false
        poly_com=true
        poly_cols=$cols
        merged=true
        ;;

    pedersen)
        cp_link=false
        poly_com=true
        pedersen=true
        # if [ "$poly_cols" -lt 3 ]; then
        #     poly_cols=3
        # fi
        ;;

    zkfft)
        cp_link=true
        poly_com=false
        zkfft=true
        ;;

    bary)
        cp_link=true
        poly_com=false
        bary=true
        ;;

    cp_link_lego)
        # LegoSNARK CP_link (Kiltz-Wee QA-NIZK for linear subspaces) between a Pedersen
        # commitment to the weights and the halo2/KZG advice-column commitments.
        # Uses the same circuit layout as Apollo (weights copied into poly_cols columns).
        cp_link=true
        poly_com=false
        lego=true
        ;;
    *)
        echo "Error: Unknown case '$case'"
        echo "Available cases: mnist, resnet, dlrm, mobilenet, vgg, gpt2, diffusion"
        exit 1
        ;;
esac

$dir/target/release/time_circuit $dir/examples/cifar/$name.msgpack $dir/examples/cifar/$name_ipt\_input.msgpack $pc_type $poly_com $poly_cols $rows $cols $cp_link $pedersen $num_runs $dir $slow $zkfft $bary $lego $merged
