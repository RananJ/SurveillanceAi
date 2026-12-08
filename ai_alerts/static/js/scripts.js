document.addEventListener("DOMContentLoaded", function () {
  const ALERTS_API_URL = "/api/alerts/";
  const POLL_INTERVAL_MS = 10000;

  const alertsContainer = document.getElementById("alerts-container");
  const searchInput = document.getElementById("search-input");
  const detailPlaceholder = document.getElementById("detail-placeholder");
  const detailContent = document.getElementById("detail-content");
  const videoPlayer = document.getElementById("video-player");
  const videoUnavailable = document.getElementById("video-unavailable");
  const detailTimestamp = document.getElementById("detail-timestamp");
  const detailCamera = document.getElementById("detail-camera");
  const detailViolations = document.getElementById("detail-violations");
  const detailSummary = document.getElementById("detail-summary");

  let selectedAlertId = null;
  let searchDebounce = null;

  loadData();
  setInterval(loadData, POLL_INTERVAL_MS);

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(loadData, 250);
    });
  }

  async function loadData() {
    try {
      const query = searchInput ? searchInput.value.trim() : "";
      const url = query
        ? `${ALERTS_API_URL}?q=${encodeURIComponent(query)}`
        : ALERTS_API_URL;
      const alertsResponse = await fetch(url);
      if (!alertsResponse.ok) {
        throw new Error(`HTTP ${alertsResponse.status}`);
      }
      const payload = await alertsResponse.json();
      const alerts = Array.isArray(payload) ? payload : payload.results || [];
      populateAlertFeed(alerts);
    } catch (error) {
      console.error("Failed to load data:", error);
      alertsContainer.innerHTML =
        '<p class="placeholder">Error loading data.</p>';
    }
  }

  function populateAlertFeed(data) {
    if (data.length === 0) {
      alertsContainer.innerHTML = '<p class="placeholder">No alerts found.</p>';
      return;
    }

    alertsContainer.innerHTML = "";

    data.forEach((alert) => {
      const item = document.createElement("div");
      item.className = "alert-item";
      item.dataset.alertId = alert.id;
      if (selectedAlertId === alert.id) {
        item.classList.add("selected");
      }

      const timestamp = new Date(alert.timestamp).toLocaleString();

      const titleParagraph = document.createElement("p");
      const titleStrong = document.createElement("strong");
      titleStrong.textContent = alert.violations || "Safety Violation";
      titleParagraph.appendChild(titleStrong);

      const timeSpan = document.createElement("span");
      timeSpan.className = "timestamp";
      timeSpan.textContent = timestamp;

      item.appendChild(titleParagraph);
      item.appendChild(timeSpan);

      item.addEventListener("click", () => {
        selectedAlertId = alert.id;
        displayAlertDetails(alert);
        document
          .querySelectorAll(".alert-item")
          .forEach((el) => el.classList.remove("selected"));
        item.classList.add("selected");
      });

      alertsContainer.appendChild(item);
    });
  }

  function displayAlertDetails(alert) {
    detailPlaceholder.classList.add("hidden");
    detailContent.classList.remove("hidden");

    if (alert.video_url) {
      videoPlayer.classList.remove("hidden");
      if (videoUnavailable) {
        videoUnavailable.classList.add("hidden");
      }
      videoPlayer.src = alert.video_url;
    } else {
      videoPlayer.pause();
      videoPlayer.removeAttribute("src");
      videoPlayer.load();
      videoPlayer.classList.add("hidden");
      if (videoUnavailable) {
        videoUnavailable.classList.remove("hidden");
      }
    }

    detailTimestamp.textContent = new Date(alert.timestamp).toLocaleString();
    detailCamera.textContent = alert.camera_id || "Unknown";
    detailViolations.textContent = alert.violations || "None";
    detailSummary.textContent = alert.summary || "No summary available.";
  }
});
