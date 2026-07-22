// Real-time ASR WebSocket Client Controller

let socket = null;
let audioContext = null;
let micStream = null;
let scriptNode = null;
let isRecording = false;
let finalizedSentences = [];
let interimText = "";
let finalizationTimeout = null;

// DOM Elements
const micButton = document.getElementById("mic-button");
const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const controlStatusText = document.getElementById("control-status-text");
const finalizedTextSpan = document.getElementById("finalized-text");
const interimTextSpan = document.getElementById("interim-text");
const emptyTranscriptMsg = document.getElementById("empty-transcript-msg");
const resetButton = document.getElementById("reset-button");
const waveVisualizer = document.getElementById("wave-visualizer");

// Metrics DOM Elements
const eouProgressBar = document.getElementById("eou-progress-bar");
const eouValue = document.getElementById("eou-value");
const eobProgressBar = document.getElementById("eob-progress-bar");
const eobValue = document.getElementById("eob-value");
const processingTimeValue = document.getElementById("processing-time-value");
const eouLatencyValue = document.getElementById("eou-latency-value");

// Initialize Visualizer Bars
const NUM_BARS = 30;
const waveBars = [];
for (let i = 0; i < NUM_BARS; i++) {
    const bar = document.createElement("div");
    bar.className = "wave-bar";
    waveVisualizer.appendChild(bar);
    waveBars.push(bar);
}

// Function to update status
function updateStatus(state) {
    statusDot.className = "status-dot";
    resetButton.disabled = state !== "connected";
    
    switch (state) {
        case "disconnected":
            statusDot.classList.add("disconnected");
            statusText.textContent = "Disconnected";
            controlStatusText.textContent = "Server Offline";
            micButton.disabled = true;
            break;
        case "connecting":
            statusDot.classList.add("connecting");
            statusText.textContent = "Connecting...";
            controlStatusText.textContent = "Connecting to ASR Server...";
            micButton.disabled = true;
            break;
        case "connected":
            statusDot.classList.add("connected");
            statusText.textContent = "Connected";
            controlStatusText.textContent = isRecording ? "Recording Live Voice..." : "Ready to Record";
            micButton.disabled = false;
            break;
    }
}

// Compute WebSocket URL
const getWebSocketUrl = () => {
    const loc = window.location;
    const protocol = loc.protocol === "https:" ? "wss:" : "ws:";
    // Fallback if index.html is opened directly in browser via file://
    const host = loc.host ? loc.host : "localhost:8000";
    return `${protocol}//${host}/ws`;
};

// Connect to WebSocket Server
function connectWebSocket() {
    updateStatus("connecting");
    const wsUrl = getWebSocketUrl();
    console.log(`Connecting to WebSocket: ${wsUrl}`);
    
    socket = new WebSocket(wsUrl);
    
    socket.onopen = () => {
        console.log("WebSocket connection established.");
        updateStatus("connected");
    };
    
    socket.onclose = () => {
        console.log("WebSocket connection closed.");
        updateStatus("disconnected");
        stopRecording();
        // Reconnect after 3 seconds
        setTimeout(connectWebSocket, 3000);
    };
    
    socket.onerror = (error) => {
        console.error("WebSocket error:", error);
        updateStatus("disconnected");
    };
    
    socket.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleAsrMessage(data);
    };
}

// Render the cumulative dictation
function renderTranscript() {
    const hasContent = finalizedSentences.length > 0 || interimText;
    if (!hasContent) {
        emptyTranscriptMsg.style.display = "block";
        finalizedTextSpan.textContent = "";
        interimTextSpan.textContent = "";
        return;
    }
    emptyTranscriptMsg.style.display = "none";

    // Display finalized text
    finalizedTextSpan.textContent = finalizedSentences.join(" ");

    // Display interim text
    if (interimText) {
        // Add a leading space if we already have finalized sentences
        interimTextSpan.textContent = (finalizedSentences.length > 0 ? " " : "") + interimText;
    } else {
        interimTextSpan.textContent = "";
    }

    // Auto-scroll
    const box = document.getElementById("live-transcript-box");
    box.scrollTop = box.scrollHeight;
}

// Handle ASR Messages from Server
function handleAsrMessage(data) {
    if (data.error) {
        console.error("Server ASR Error:", data.error);
        alert(data.error);
        return;
    }

    if (data.status === "reset_completed") {
        console.log("ASR cache successfully reset.");
        return;
    }

    // Extract values
    const text = data.text || "";
    const isFinal = data.is_final;
    const eouProb = data.eou_prob !== null ? data.eou_prob : 0.0;
    const eobProb = data.eob_prob !== null ? data.eob_prob : 0.0;
    const processingTime = data.processing_time !== null ? (data.processing_time * 1000).toFixed(0) : null;
    const eouLatency = data.eou_latency !== null ? (data.eou_latency * 1000).toFixed(0) : null;

    // Update UI Metrics
    eouProgressBar.style.width = `${(eouProb * 100).toFixed(0)}%`;
    eouValue.textContent = `${(eouProb * 100).toFixed(1)}%`;
    eobProgressBar.style.width = `${(eobProb * 100).toFixed(0)}%`;
    eobValue.textContent = `${(eobProb * 100).toFixed(1)}%`;
    
    if (processingTime !== null) {
        processingTimeValue.textContent = `${processingTime} ms`;
    }
    if (eouLatency !== null) {
        eouLatencyValue.textContent = `${eouLatency} ms`;
    } else {
        eouLatencyValue.textContent = "-- ms";
    }

    // Clean text
    let cleanText = text
        .replace(/<EOU>/g, "")
        .replace(/<EOB>/g, "")
        .trim();

    // Clear any pending timeout since we got a new message
    if (finalizationTimeout) {
        clearTimeout(finalizationTimeout);
        finalizationTimeout = null;
    }

    if (isFinal) {
        if (cleanText) {
            interimText = (interimText ? interimText + " " : "") + cleanText;
        }
        finalizeCurrentTurn(interimText);
    } else {
        // Interim update
        if (cleanText) {
            // Clear any pending timeout since we got a new message
            if (finalizationTimeout) {
                clearTimeout(finalizationTimeout);
                finalizationTimeout = null;
            }

            interimText = (interimText ? interimText + " " : "") + cleanText;
            renderTranscript();

            // Set a timeout to auto-finalize if no new words are spoken for 1.5 seconds
            finalizationTimeout = setTimeout(() => {
                finalizeCurrentTurn(interimText);
            }, 1500);
        }
    }
}

// Helper to finalize the current speaking turn into a sentence
function finalizeCurrentTurn(textToFinalize) {
    if (finalizationTimeout) {
        clearTimeout(finalizationTimeout);
        finalizationTimeout = null;
    }

    let sentence = textToFinalize.trim();
    if (sentence) {
        // Capitalize first letter
        sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);
        // Append a period if it doesn't end with a punctuation mark
        if (!/[.!?]$/.test(sentence)) {
            sentence += ".";
        }
        finalizedSentences.push(sentence);
        console.log("Finalized sentence:", sentence);
    }
    interimText = "";
    renderTranscript();

    // Reset the server's cache state for the next turn
    if (socket && socket.readyState === WebSocket.OPEN) {
        console.log("Resetting server state for next turn...");
        socket.send("reset");
    }
}

// Start Microphone Audio Recording and streaming
async function startRecording() {
    if (isRecording) return;
    
    try {
        // Request Microphone access
        micStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
            }
        });
        
        // Create AudioContext. Force sample rate to 16000Hz (downsampling natively in browser)
        audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: 16000
        });
        
        const source = audioContext.createMediaStreamSource(micStream);
        
        // ScriptProcessor with 1024 buffer size (~64ms chunks)
        scriptNode = audioContext.createScriptProcessor(1024, 1, 1);
        
        scriptNode.onaudioprocess = (event) => {
            if (!isRecording || !socket || socket.readyState !== WebSocket.OPEN) return;
            
            const inputData = event.inputBuffer.getChannelData(0);
            
            // 1. Convert float samples to 16-bit Signed PCM
            const pcmData = new Int16Array(inputData.length);
            let totalVolume = 0;
            
            for (let i = 0; i < inputData.length; i++) {
                const s = Math.max(-1, Math.min(1, inputData[i]));
                pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                totalVolume += s * s;
            }
            
            // 2. Stream raw binary buffer to server
            socket.send(pcmData.buffer);
            
            // 3. Update Visualizer (RMS volume calculation)
            const rms = Math.sqrt(totalVolume / inputData.length);
            animateVisualizer(rms);
        };
        
        source.connect(scriptNode);
        scriptNode.connect(audioContext.destination);
        
        isRecording = true;
        micButton.classList.add("recording");
        controlStatusText.textContent = "Recording Live Voice...";
        console.log("Microphone recording and streaming started.");
        
    } catch (err) {
        console.error("Error accessing microphone:", err);
        alert("Could not access your microphone. Please check system permissions.");
        stopRecording();
    }
}

// Stop Microphone recording
function stopRecording() {
    if (!isRecording) return;
    
    isRecording = false;
    micButton.classList.remove("recording");
    controlStatusText.textContent = "Ready to Record";
    
    // Cleanup Audio graph
    if (scriptNode) {
        scriptNode.disconnect();
        scriptNode = null;
    }
    
    if (audioContext) {
        if (audioContext.state !== "closed") {
            audioContext.close();
        }
        audioContext = null;
    }
    
    if (micStream) {
        micStream.getTracks().forEach(track => track.stop());
        micStream = null;
    }
    
    // Clear Visualizer
    animateVisualizer(0);
    console.log("Microphone recording stopped.");
}

// Dynamic Visualizer animation based on audio energy
function animateVisualizer(volume) {
    // scale volume to height (RMS is generally 0 to 0.5 for speech)
    const baseHeight = Math.min(100, volume * 150);
    
    waveBars.forEach((bar, index) => {
        if (volume === 0) {
            bar.style.height = "5px";
            return;
        }
        // Add random variation to bar heights to make it look like a frequency response visualizer
        const randomScale = 0.5 + Math.random() * 0.7;
        const height = Math.max(5, baseHeight * randomScale);
        bar.style.height = `${height}px`;
    });
}

// Setup Event Listeners
micButton.addEventListener("click", () => {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
});

resetButton.addEventListener("click", () => {
    if (socket && socket.readyState === WebSocket.OPEN) {
        console.log("Sending manual reset to server...");
        socket.send("reset");
        
        if (finalizationTimeout) {
            clearTimeout(finalizationTimeout);
            finalizationTimeout = null;
        }
        
        // Clear history text in UI
        finalizedSentences = [];
        interimText = "";
        renderTranscript();
        
        // Reset metrics values
        eouProgressBar.style.width = "0%";
        eouValue.textContent = "0.0%";
        eobProgressBar.style.width = "0%";
        eobValue.textContent = "0.0%";
        processingTimeValue.textContent = "-- ms";
        eouLatencyValue.textContent = "-- ms";
    }
});

// Start connection on load
connectWebSocket();
