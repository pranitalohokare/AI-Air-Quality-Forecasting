
package com.airquality.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.text.font.FontWeight
import androidx.core.content.ContextCompat
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import com.google.android.gms.tasks.CancellationTokenSource
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContent {
            MaterialTheme {
                AirQualityScreen()
            }
        }
    }
}

@Composable
fun AirQualityScreen() {

    val context = LocalContext.current

    val fusedLocationClient = remember {
        LocationServices.getFusedLocationProviderClient(context)
    }

    var city by remember { mutableStateOf("") }
    var message by remember { mutableStateOf("Welcome!") }
    var aqi by remember { mutableStateOf("--") }
    var pm25 by remember { mutableStateOf("--") }
    var pm10 by remember { mutableStateOf("--") }
    var airStatus by remember {
        mutableStateOf("Waiting for data")
    }

    // FETCH AIR QUALITY DATA

    fun fetchAirQuality(latitude: Double, longitude: Double) {

        message = "Fetching live air quality data..."

        Thread {
            try {

                val apiUrl =
                    "https://air-quality-api.open-meteo.com/v1/air-quality" +
                            "?latitude=$latitude&longitude=$longitude" +
                            "&current=us_aqi,pm2_5,pm10&timezone=auto"

                val connection =
                    URL(apiUrl).openConnection() as HttpURLConnection

                connection.connectTimeout = 15000
                connection.readTimeout = 15000
                connection.requestMethod = "GET"

                val response = connection.inputStream
                    .bufferedReader().use { it.readText() }

                connection.disconnect()

                val json = JSONObject(response)
                val current = json.getJSONObject("current")

                val aqiValue = current.optInt("us_aqi", -1)
                val pm25Value = current.optDouble("pm2_5", Double.NaN)
                val pm10Value = current.optDouble("pm10", Double.NaN)

                val status = when {
                    aqiValue < 0 -> "Data unavailable"
                    aqiValue <= 50 -> "Good"
                    aqiValue <= 100 -> "Moderate"
                    aqiValue <= 150 ->
                        "Unhealthy for Sensitive Groups"
                    aqiValue <= 200 -> "Unhealthy"
                    aqiValue <= 300 -> "Very Unhealthy"
                    else -> "Hazardous"
                }

                context.mainExecutor.execute {

                    aqi = if (aqiValue >= 0) {
                        aqiValue.toString()
                    } else "--"

                    pm25 = if (pm25Value.isFinite()) {
                        String.format("%.2f", pm25Value)
                    } else "--"

                    pm10 = if (pm10Value.isFinite()) {
                        String.format("%.2f", pm10Value)
                    } else "--"

                    airStatus = status
                    message = "Air quality data updated successfully!"
                }

            } catch (e: Exception) {

                context.mainExecutor.execute {
                    message = "API Error: ${e.message}"
                }
            }

        }.start()
    }

    // SEARCH CITY

    fun searchCity() {

        val cityName = city.trim()

        if (cityName.isBlank()) {
            message = "Please enter a city name."
            return
        }

        message = "Searching for $cityName..."

        Thread {
            try {

                val encodedCity =
                    URLEncoder.encode(cityName, "UTF-8")

                val url =
                    "https://geocoding-api.open-meteo.com/v1/search" +
                            "?name=$encodedCity&count=1&language=en&format=json"

                val connection =
                    URL(url).openConnection() as HttpURLConnection

                connection.connectTimeout = 15000
                connection.readTimeout = 15000

                val response = connection.inputStream
                    .bufferedReader().use { it.readText() }

                connection.disconnect()

                val json = JSONObject(response)
                val results = json.optJSONArray("results")

                if (results != null && results.length() > 0) {

                    val location = results.getJSONObject(0)

                    val latitude = location.getDouble("latitude")
                    val longitude = location.getDouble("longitude")
                    val foundCity = location.getString("name")

                    context.mainExecutor.execute {
                        message = "Location found: $foundCity"
                        fetchAirQuality(latitude, longitude)
                    }

                } else {

                    context.mainExecutor.execute {
                        message = "City not found. Try another city."
                    }
                }

            } catch (e: Exception) {

                context.mainExecutor.execute {
                    message = "Search error: ${e.message}"
                }
            }

        }.start()
    }

    // GET CURRENT GPS LOCATION

    fun getCurrentLocation() {

        try {

            message = "Getting your location..."

            fusedLocationClient.getCurrentLocation(
                Priority.PRIORITY_HIGH_ACCURACY,
                CancellationTokenSource().token
            ).addOnSuccessListener { location ->

                if (location != null) {

                    message = "Location found!"

                    fetchAirQuality(
                        location.latitude,
                        location.longitude
                    )

                } else {

                    message = "Location unavailable. Enable GPS."
                }

            }.addOnFailureListener {

                message = "Location error: ${it.message}"
            }

        } catch (e: SecurityException) {

            message = "Location permission required."
        }
    }

    // LOCATION PERMISSION

    val permissionLauncher =
        rememberLauncherForActivityResult(
            ActivityResultContracts.RequestMultiplePermissions()
        ) { permissions ->

            if (
                permissions[Manifest.permission.ACCESS_FINE_LOCATION] == true ||
                permissions[Manifest.permission.ACCESS_COARSE_LOCATION] == true
            ) {

                getCurrentLocation()

            } else {

                message = "Location permission denied."
            }
        }

    // USER INTERFACE

    Scaffold { innerPadding ->

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(20.dp)
                .verticalScroll(rememberScrollState()),

            horizontalAlignment = Alignment.CenterHorizontally
        ) {

            Text(
                text = "AirQualityApp",
                style = MaterialTheme.typography.headlineLarge,
                fontWeight = FontWeight.Bold
            )

            Spacer(modifier = Modifier.height(10.dp))

            Text("Breathe Better, Live Better")

            Spacer(modifier = Modifier.height(30.dp))

            OutlinedTextField(
                value = city,
                onValueChange = { city = it },
                label = { Text("Enter City Name") },
                placeholder = { Text("Example: Pune") },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true
            )

            Spacer(modifier = Modifier.height(15.dp))

            Button(
                onClick = {
                    searchCity()
                },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Search Air Quality")
            }

            Spacer(modifier = Modifier.height(12.dp))

            OutlinedButton(
                onClick = {

                    val fine = ContextCompat.checkSelfPermission(
                        context,
                        Manifest.permission.ACCESS_FINE_LOCATION
                    ) == PackageManager.PERMISSION_GRANTED

                    val coarse = ContextCompat.checkSelfPermission(
                        context,
                        Manifest.permission.ACCESS_COARSE_LOCATION
                    ) == PackageManager.PERMISSION_GRANTED

                    if (fine || coarse) {

                        getCurrentLocation()

                    } else {

                        permissionLauncher.launch(
                            arrayOf(
                                Manifest.permission.ACCESS_FINE_LOCATION,
                                Manifest.permission.ACCESS_COARSE_LOCATION
                            )
                        )
                    }
                },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text("Use My Current Location")
            }

            Spacer(modifier = Modifier.height(25.dp))

            HorizontalDivider()

            Spacer(modifier = Modifier.height(20.dp))

            Text(
                text = "Air Quality Information",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold
            )

            Spacer(modifier = Modifier.height(15.dp))

            Card(
                modifier = Modifier.fillMaxWidth()
            ) {

                Column(
                    modifier = Modifier.padding(20.dp)
                ) {

                    Text("US AQI: $aqi")

                    Spacer(modifier = Modifier.height(10.dp))

                    Text("PM2.5: $pm25 µg/m³")

                    Spacer(modifier = Modifier.height(10.dp))

                    Text("PM10: $pm10 µg/m³")

                    Spacer(modifier = Modifier.height(10.dp))

                    Text("Air Quality Status: $airStatus")
                }
            }

            Spacer(modifier = Modifier.height(20.dp))

            Text(
                text = message,
                style = MaterialTheme.typography.bodyLarge
            )
        }
    }
}
