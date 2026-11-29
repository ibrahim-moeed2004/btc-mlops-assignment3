from locust import HttpUser, task, between


class BitcoinForecastUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(5)
    def predict(self):
        self.client.post(
            "/predict",
            json={"forecast_days": 7},
        )

    @task(1)
    def health(self):
        self.client.get("/health")
