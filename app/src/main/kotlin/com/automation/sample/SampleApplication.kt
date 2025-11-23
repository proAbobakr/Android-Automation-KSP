package com.automation.sample

import android.app.Application
import com.automation.annotations.di.CollectModules
import com.automation.sample.di.appModule
import org.koin.android.ext.koin.androidContext
import org.koin.android.ext.koin.androidLogger
import org.koin.core.context.startKoin

/**
 * Sample Application demonstrating KSP-generated Koin modules.
 *
 * The @CollectModules annotation generates a `generatedModules` list
 * containing all Koin modules annotated with @GenerateKoinModule.
 */
@CollectModules
class SampleApplication : Application() {

    override fun onCreate() {
        super.onCreate()

        startKoin {
            androidLogger()
            androidContext(this@SampleApplication)
            modules(
                appModule,
                // generatedModules // Uncomment after first build to use generated modules
            )
        }
    }
}
