document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const sourceSelect = document.getElementById('source-select');
    const srToggle = document.getElementById('sr-toggle');
    const detectionCount = document.getElementById('detection-count');
    const fpsCount = document.getElementById('fps-count');
    const cpuVal = document.getElementById('cpu-val');
    const cpuBar = document.getElementById('cpu-bar');
    const ramVal = document.getElementById('ram-val');
    const ramBar = document.getElementById('ram-bar');
    const eventList = document.getElementById('event-list');
    
    let lastDetectionCount = 0;

    // Fetch stats periodically
    setInterval(() => {
        fetch('/api/stats')
            .then(res => res.json())
            .then(data => {
                // Update Analytics
                detectionCount.innerText = data.total_detections;
                fpsCount.innerText = data.fps;
                
                // Update System Health
                cpuVal.innerText = `${data.cpu_usage}%`;
                cpuBar.style.width = `${data.cpu_usage}%`;
                
                // Change color based on load
                cpuBar.style.backgroundColor = data.cpu_usage > 80 ? 'var(--danger)' : 
                                              data.cpu_usage > 50 ? 'var(--warning)' : 'var(--accent-color)';
                
                ramVal.innerText = `${data.ram_usage}%`;
                ramBar.style.width = `${data.ram_usage}%`;
                
                // Log event if new detections occur
                if (data.total_detections > lastDetectionCount) {
                    addEvent(`Detected ${data.total_detections} camouflaged target(s).`, 'warning');
                } else if (data.total_detections < lastDetectionCount && data.total_detections === 0) {
                    addEvent('All targets cleared from view.', 'success');
                }
                
                lastDetectionCount = data.total_detections;
            })
            .catch(err => console.error("Error fetching stats:", err));
    }, 1000);

    // Handle Source Change
    sourceSelect.addEventListener('change', (e) => {
        const source = e.target.value;
        addEvent(`Changing feed source to: ${source}`, 'info');
        
        fetch('/api/set_source', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source: source })
        })
        .then(res => res.json())
        .then(data => {
            console.log("Source updated:", data);
        });
    });

    // Handle Super Resolution Toggle
    srToggle.addEventListener('change', (e) => {
        const enabled = e.target.checked;
        addEvent(`Real-ESRGAN Super Resolution ${enabled ? 'Enabled' : 'Disabled'}`, 'info');
        
        fetch('/api/toggle_sr', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enable_sr: enabled })
        });
    });

    // Utility: Add Event to List
    function addEvent(message, type) {
        const li = document.createElement('li');
        let icon = 'fa-info-circle';
        let colorClass = '';
        
        if (type === 'warning') {
            icon = 'fa-triangle-exclamation';
            colorClass = 'text-warning';
        } else if (type === 'success') {
            icon = 'fa-check-circle';
            colorClass = 'text-success'; // Ensure you have this class, defaults to white/grey if not
            li.style.color = 'var(--success)';
        } else if (type === 'danger') {
            icon = 'fa-radiation';
            colorClass = 'text-danger';
        }
        
        const time = new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit', second:'2-digit'});
        
        li.innerHTML = `[${time}] <i class="fa-solid ${icon} ${colorClass}"></i> ${message}`;
        eventList.prepend(li);
        
        // Keep only last 50 events
        if (eventList.children.length > 50) {
            eventList.lastChild.remove();
        }
    }
});
